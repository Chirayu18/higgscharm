import argparse
import gc
import glob
import json
import logging
import subprocess
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml
from coffea.processor import accumulate
from coffea.util import load, save

from analysis.filesets.utils import (get_process_sample_map,
                                     get_workflow_key_process_map)
from analysis.postprocess.plotter import CoffeaPlotter
from analysis.postprocess.postprocessor import (save_histograms_by_process,
                                                save_histograms_by_sample)
from analysis.postprocess.utils import (clear_output_directory,
                                        combine_cutflows, combine_event_tables,
                                        df_to_latex,
                                        format_cutflow_with_efficiency,
                                        get_results_report,
                                        load_processed_histograms,
                                        merge_parquets_by_sample,
                                        merge_shifted_parquets_by_sample,
                                        print_header, setup_logger)
from analysis.workflows.config import WorkflowConfigBuilder

OUTPUT_DIR = Path.cwd() / "outputs"


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-w",
        "--workflow",
        dest="workflow",
        required=True,
        type=str,
        choices=[
            f.stem for f in (Path.cwd() / "analysis" / "workflows").glob("*.yaml")
        ],
        help="workflow to run",
    )
    parser.add_argument(
        "-y",
        "--year",
        required=True,
        choices=[
            "2022",
            "2023",
            "2022preEE",
            "2022postEE",
            "2023preBPix",
            "2023postBPix",
        ],
        help="Data year",
    )
    parser.add_argument(
        "--log", action="store_true", help="Enable log scale for y-axis"
    )
    parser.add_argument(
        "--postprocess", action="store_true", help="Enable postprocessing"
    )
    parser.add_argument("--plot", action="store_true", help="Enable plotting")
    parser.add_argument(
        "--yratio_limits",
        type=float,
        nargs=2,
        default=(0.5, 1.5),
        help="Set y-axis ratio limits",
    )
    parser.add_argument(
        "--extension",
        type=str,
        default="pdf",
        choices=["pdf", "png"],
        help="Output file extension for plots",
    )
    parser.add_argument(
        "--group_by",
        type=str,
        default="process",
        help="Axis to group by (e.g., 'process', or a JSON dict)",
    )
    parser.add_argument(
        "--pass_axis",
        type=str,
        default=None,
        help="Binary axis (e.g., 'is_passing_lepton')",
    )
    parser.add_argument(
        "--nocutflow", action="store_true", help="Enable postprocessing"
    )
    parser.add_argument(
        "--output_format",
        type=str,
        default="coffea",
        choices=["coffea", "parquet"],
        help="Format of output files",
    )
    parser.add_argument(
        "--skipmerging", action="store_true", help="Skip parquet outputs merging"
    )
    parser.add_argument(
        "--nworkers",
        type=int,
        default=0,
        help="Threads for parallel parquet merging (0 = min(16, ncpu))",
    )
    parser.add_argument("--blind", action="store_true", help="Blind data")
    parser.add_argument(
        "--mode",
        choices=["train", "run", "legacy"],
        default=None,
        help="train: check every job and merge the slim trees per sample/shift; "
             "run: check every job and merge the RUN template outputs; "
             "legacy: postprocess/plot the legacy outputs in <root>/outputs/<workflow>__legacy[_<arm>]/<year> "
             "(unset: the historical <cwd>/outputs/<workflow>/<year>)",
    )
    parser.add_argument("--arm", choices=["A", "B"], default=None,
                        help="--mode run/legacy on an inclusive A/B workflow: the signal arm of the jobs")
    parser.add_argument("--jobs_dir", default="condor", help="prepared job directory (default: ./condor)")
    parser.add_argument("--output_root", default=None,
                        help="TRAIN/RUN: require all prepared jobs to write below this campaign root; "
                             "legacy: the --output_root the jobs were prepared with (default: <cwd>)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--exclusions", default=None,
                        help="YAML {sample: reason} of MC samples knowingly left out of coverage")
    parser.add_argument("--fileset_json", default=None, help="frozen fileset JSON for the coverage check")
    parser.add_argument("--remerge", action="store_true",
                        help="replace an existing merged output (rebuilt from the job outputs)")

    return parser.parse_args()


def check_output_dir(workflow: str, year: str) -> Path:
    # `workflow` is the output directory name (<workflow>__legacy[_<arm>] in legacy mode)
    """
    Verify that the output directory exists for the given workflow and year.
    - For years 2022 and 2023, both pre/post sub-year directories must exist
      before creating the parent directory.
    - Returns the valid Path if successful.
    - Raises FileNotFoundError if required directories are missing.
    """

    output_dir = OUTPUT_DIR / workflow / year

    if output_dir.exists():
        return output_dir

    # Years that require both pre and post subdirectories
    aux_map = {
        "2022": ["2022preEE", "2022postEE"],
        "2023": ["2023preBPix", "2023postBPix"],
    }

    if year in aux_map:
        pre_year, post_year = [OUTPUT_DIR / workflow / y for y in aux_map[year]]

        # Collect missing subdirectories
        missing = [str(p) for p in (pre_year, post_year) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing required directories for year {year}: {', '.join(missing)}"
            )

        # Create the parent directory if both pre and post exist
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    # Case for sub-years or any other invalid year
    raise FileNotFoundError(f"Could not find outputs at {output_dir}")


def get_sample_name(filename: str, year: str) -> str:
    """return sample name from filename"""
    sample_name = Path(filename).stem
    if sample_name.rsplit("_")[-1].isdigit():
        sample_name = "_".join(sample_name.rsplit("_")[:-1])
    return sample_name.replace(f"{year}_", "")


def load_year_histograms(workflow: str, year: str):
    """load and merge histograms from pre/post years"""
    aux_map = {
        "2022": ["2022preEE", "2022postEE"],
        "2023": ["2023preBPix", "2023postBPix"],
    }
    pre_year, post_year = aux_map[year]
    base_path = OUTPUT_DIR / workflow
    pre_file = base_path / pre_year / f"{pre_year}_processed_histograms.coffea"
    post_file = base_path / post_year / f"{post_year}_processed_histograms.coffea"
    return accumulate([load(pre_file), load(post_file)])


def load_histogram_file(path: Path):
    return load(path) if path.exists() else None


def plot_variable(variable: str, group_by, histogram_config) -> bool:
    """decide whether to plot a given variable under group_by mode"""
    if isinstance(group_by, str) and group_by == "process":
        return True
    for hist_key, variables in histogram_config.layout.items():
        if variable in variables and group_by["name"] in variables:
            return group_by["name"] != variable
    return False


if __name__ == "__main__":
    args = parse_arguments()

    # output directory name: the workflow, or <workflow>__legacy[_<arm>] for --mode legacy
    out_name = args.workflow
    if args.mode == "legacy":
        from analysis.processing_modes import check_arm
        from analysis.utils.output_dir_maker import output_workflow_name
        from analysis.postprocess.utils import set_legacy_routeb
        check_arm(args.workflow, args.arm, "legacy")
        out_name = output_workflow_name(args.workflow, "legacy", args.arm)
        if args.output_root:
            OUTPUT_DIR = Path(args.output_root) / "outputs"
        # Route B samples are normalised from the stitch/sumw records of the legacy jobs
        set_legacy_routeb(args.workflow, args.arm)

    if args.mode in ("train", "run"):
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        from analysis.postprocess.modes import merge_train, merge_run
        if args.mode == "train":
            dest, summary = merge_train(args.workflow, args.year, args.jobs_dir, args.folds,
                                        args.exclusions, args.fileset_json, args.remerge, args.output_root)
            print(f"{dest}: {summary['markers']} jobs, {len(summary['rows'])} merged trees")
        else:
            print(merge_run(args.workflow, args.year, args.arm, args.jobs_dir, args.remerge,
                            args.exclusions, args.fileset_json, args.output_root))
        raise SystemExit(0)

    try:
        group_by = json.loads(args.group_by)
    except json.JSONDecodeError:
        group_by = args.group_by

    output_dir = check_output_dir(out_name, args.year)
    clear_output_directory(output_dir, "txt")
    setup_logger(output_dir)

    config_builder = WorkflowConfigBuilder(workflow=args.workflow)
    workflow_config = config_builder.build_workflow_config()
    histogram_config = workflow_config.histogram_config
    event_selection = workflow_config.event_selection
    categories = event_selection["categories"]
    processed_histograms = None

    if "data" not in workflow_config.datasets:
        args.blind = True

    if args.postprocess and (args.year not in ["2022", "2023"]):
        print_header(f"Running postprocess for {args.year}")
        logging.info(f"Reading outputs from: {output_dir}")

        output_files = [
            f
            for f in glob.glob(f"{output_dir}/*/*.coffea", recursive=True)
            if not Path(f).stem.startswith("cutflow")
            and not Path(f).stem.startswith("processed")
        ]

        grouped_outputs = defaultdict(list)
        for output_file in output_files:
            sample_name = get_sample_name(output_file, args.year)
            grouped_outputs[sample_name].append(output_file)

        process_samples_map = get_process_sample_map(grouped_outputs.keys(), args.year)

        if args.output_format == "parquet":
            if not args.skipmerging:
                merge_parquets_by_sample(
                    output_dir, args.year, categories, max_workers=args.nworkers
                )
                # object-shift parquets (object_shifts: true) -> <shift>/<sample>.parquet
                merge_shifted_parquets_by_sample(
                    output_dir, args.year, categories, max_workers=args.nworkers
                )

        for sample in grouped_outputs:
            save_histograms_by_sample(
                grouped_outputs,
                sample,
                args.year,
                output_dir,
                categories,
                workflow_config,
                args.nocutflow,
                args.output_format,
                args.skipmerging,
            )
            gc.collect()

        for process in process_samples_map:
            save_histograms_by_process(
                process,
                output_dir,
                process_samples_map,
                categories,
                args.nocutflow,
                args.output_format,
            )
            gc.collect()

        processed_histograms = load_processed_histograms(
            args.year,
            output_dir,
            process_samples_map,
        )

        for category in categories:
            logging.info(f"category: {category}")
            category_dir = output_dir / str(category)

            if not args.nocutflow:
                print_header(f"Cutflow")
                cutflow_df = pd.DataFrame()
                for process in process_samples_map:
                    cutflow_file = category_dir / f"cutflow_{category}_{process}.csv"
                    cutflow_df = pd.concat(
                        [cutflow_df, pd.read_csv(cutflow_file, index_col=[0])], axis=1
                    )

                columns_to_drop = []
                key_process_map = get_workflow_key_process_map(
                    workflow_config, args.year
                )
                if "signal" in workflow_config.datasets:
                    signal_keys = [k for k in workflow_config.datasets["signal"]]
                    signals = [key_process_map[key] for key in signal_keys]
                    columns_to_drop += signals

                if not args.blind:
                    columns_to_drop += ["Data"]

                total_background = cutflow_df.drop(columns=columns_to_drop).sum(axis=1)
                cutflow_df["Total Background"] = total_background

                cutflow_index = event_selection["categories"][category]
                cutflow_df = cutflow_df.loc[cutflow_index]

                if not args.blind:
                    to_process = ["Data", "Total Background"]
                else:
                    to_process = ["Total Background"]
                cutflow_df = cutflow_df[
                    to_process
                    + [
                        process
                        for process in cutflow_df.columns
                        if process not in to_process
                    ]
                ]
                logging.info(
                    f'{cutflow_df.applymap(lambda x: f"{x:.3f}" if pd.notnull(x) else "")}\n'
                )
                cutflow_df.to_csv(f"{category_dir}/cutflow_{category}.csv")
                logging.info("\n")

            if args.workflow in ["ztoee", "ztomumu"]:
                print_header(f"Results")
                results_df = get_results_report(
                    processed_histograms,
                    workflow_config,
                    category,
                    columns_to_drop,
                    args.blind,
                )
                logging.info(
                    results_df.applymap(lambda x: f"{x:.5f}" if pd.notnull(x) else "")
                )
                logging.info("\n")
                results_df.to_csv(f"{category_dir}/results_{category}.csv")

                # save latex table
                latex_table = df_to_latex(results_df, args.blind)
                with open(category_dir / f"results_{category}.txt", "w") as f:
                    f.write(latex_table)

    if args.year in ["2022", "2023"]:
        if args.postprocess:
            print_header(f"Running postprocess for {args.year}")
            # load and accumulate processed histograms
            processed_histograms = load_year_histograms(out_name, args.year)
            save(
                processed_histograms,
                f"{output_dir}/{args.year}_processed_histograms.coffea",
            )
            identifier = "EE" if args.year == "2022" else "BPix"
            for category in categories:
                logging.info(f"category: {category}")
                category_dir = OUTPUT_DIR / out_name / args.year / category
                if not category_dir.exists():
                    category_dir.mkdir(parents=True, exist_ok=True)
                if args.workflow in ["ztoee", "ztomumu"]:
                    # load and combine results tables
                    results_pre = pd.read_csv(
                        OUTPUT_DIR
                        / out_name
                        / f"{args.year}pre{identifier}"
                        / category
                        / f"results_{category}.csv",
                        index_col=0,
                    )
                    results_post = pd.read_csv(
                        OUTPUT_DIR
                        / out_name
                        / f"{args.year}post{identifier}"
                        / category
                        / f"results_{category}.csv",
                        index_col=0,
                    )
                    combined_results = combine_event_tables(
                        results_pre, results_post, args.blind
                    )

                    print_header(f"Results")
                    logging.info(
                        combined_results.applymap(
                            lambda x: f"{x:.5f}" if pd.notnull(x) else ""
                        )
                    )
                    logging.info("\n")

                    combined_results.to_csv(category_dir / f"results_{category}.csv")

                    # save latex table
                    latex_table = df_to_latex(combined_results, args.blind)
                    with open(category_dir / f"results_{category}.txt", "w") as f:
                        f.write(latex_table)

                # load and combine cutflow tables
                if not args.nocutflow:
                    print_header(f"Cutflow")
                    cutflow_pre = pd.read_csv(
                        OUTPUT_DIR
                        / out_name
                        / f"{args.year}pre{identifier}"
                        / category
                        / f"cutflow_{category}.csv",
                        index_col=0,
                    )
                    cutflow_post = pd.read_csv(
                        OUTPUT_DIR
                        / out_name
                        / f"{args.year}post{identifier}"
                        / category
                        / f"cutflow_{category}.csv",
                        index_col=0,
                    )
                    combined_cutflow = combine_cutflows(cutflow_pre, cutflow_post)
                    combined_cutflow.to_csv(category_dir / f"cutflow_{category}.csv")
                    logging.info(
                        combined_cutflow.applymap(
                            lambda x: f"{x:.2f}" if pd.notnull(x) else ""
                        )
                    )
                    logging.info("\n")

                    # compute efficiencies
                    print_header(f"Efficiency")
                    eff_df = pd.DataFrame(index=combined_cutflow.index)
                    for col in combined_cutflow.columns:
                        eff_df[col] = (
                            combined_cutflow[col] / combined_cutflow[col].iloc[0] * 100
                        )
                    eff_df.to_csv(category_dir / f"eff_{category}.csv")
                    logging.info(eff_df)
                    logging.info("\n")

                    cutflow_eff = format_cutflow_with_efficiency(
                        combined_cutflow, eff_df
                    )
                    cutflow_eff.to_csv(category_dir / f"cutflow_eff_{category}.csv")

    if args.plot:
        subprocess.run("python3 analysis/postprocess/build_color_map.py", shell=True)
        if not args.postprocess:
            postprocess_file = output_dir / f"{args.year}_processed_histograms.coffea"
            processed_histograms = load_histogram_file(postprocess_file)
            if processed_histograms is None:
                raise ValueError(
                    f"Postprocess file not found. Please run:\n"
                    f"  'python3 run_postprocess.py -w {args.workflow} -y {args.year} --postprocess'"
                )

        print_header(f"Running plotter for {args.year}")
        plotter = CoffeaPlotter(
            workflow=args.workflow,
            processed_histograms=processed_histograms,
            year=args.year,
            output_dir=output_dir,
            group_by=group_by,
            pass_axis=args.pass_axis,
        )
        for category in categories:
            logging.info(
                f"Plotting histograms by '{group_by if group_by == 'process' else group_by['name']}' for category '{category}'"
            )
            for variable in workflow_config.histogram_config.variables:
                if args.pass_axis:
                    if variable == args.pass_axis:
                        continue
                    if histogram_config.layout == "individual":
                        print("There's only individual axes!")
                        break
                    proceed = False
                    for key, variables in histogram_config.layout.items():
                        if (variable in variables) and (args.pass_axis in variables):
                            proceed = True
                            break
                    if not proceed:
                        continue
                if plot_variable(variable, group_by, workflow_config.histogram_config):
                    logging.info(variable)
                    plotter.plot_histograms(
                        variable=variable,
                        category=category,
                        yratio_limits=args.yratio_limits,
                        log=args.log,
                        extension=args.extension,
                        blind=args.blind,
                    )
            if args.workflow.startswith("zplusl_"):
                plotter.plot_fake_rate(category)
            subprocess.run(
                f"tar -zcvf {output_dir}/{category}/{args.workflow}_{args.year}_plots.tar.gz {output_dir}/{category}/*.{args.extension}",
                shell=True,
            )
