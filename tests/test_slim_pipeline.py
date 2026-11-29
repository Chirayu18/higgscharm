"""Isolated schema-3 -> folds -> held-out templates -> ROOT/card checks."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from coffea.util import save

from analysis.features.hww import FEATURES, event_folds
from analysis.sinks.hww import labels, make_templates, channel_layout
from analysis.sinks.slim_inputs import SlimInputs, required_object_shifts
from analysis.sinks.slim_weights import apply_negrw
from analysis.stitching.hplusc_routeb import RouteBConfig, chunk_sums
from analysis.stitching.routeb_io import record_payload
from scripts.mva.split_slim import prepare_split
from scripts.combine.score_slim import score_slim, write_cards, arm_config, FS_SHAPE
from scripts.combine.build_cards_from_templates import normalize_record

YEAR = '2022postEE'
CLASSES = ['hplusc', 'higgsbkg', 'tt', 'st', 'diboson', 'vjets']


def production_meta(arm):
    return {'training_data': {'signal_arm': arm, 'source_mode': 'legacy_slim', 'legacy_slim_schema_version': 3,
                              'eras': [YEAR], 'split_eras': [YEAR], 'routeb_stitching': 'r',
                              'slim_input_manifest_sha256': 'i', 'split_manifest_sha256': 'sm'}}


class Scorer:
    folds = 5
    manifest_hash = 'm'
    def __init__(self, arm):
        self.meta = production_meta(arm)
        self.seen = []
    def score(self, x, events):
        self.seen.extend(event_folds(events).tolist())
        winner = (events.astype(np.int64) % 6 + (x[:, 0] > 1.5)) % 6
        return np.eye(6)[winner] * .7 + .05


class SlimFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.route = RouteBConfig.from_block({'4FS':['sig4'], '3FS':['sig3'], 'defer_selection':True})
        groups = {c:[c] for c in CLASSES}
        self.cfg = SimpleNamespace(event_selection={'categories':{'base':[]}},
            corrections_config={'event_weights':{'hpluscFSShape':['sig4']},'object':['jet'],'object_shifts':True},
            negrw={'model':'unused','datasets':['vjets']}, mva={'labels':{'process_groups':groups}},
            combine={'classes':CLASSES,'channels':{'SR_hplusc':'hplusc',**{'CR_'+c:c for c in CLASSES[1:]}},
                     'signal':'hplusc','binning':{'edges':[0.,.7,1.]},'shape_systematics':['shape1'],
                     'process_map':groups,'lnN':{},'rate_params':['tt'],'no_theory':['tt'],
                     'autoMCStats':10,'negrw_uncertainty':True})
        self.datasets = {s:{'era':'signal' if c=='hplusc' else 'mc','process':c,
                           'xsec':.0016626 if c=='hplusc' else 2.}
                         for s,c in [('sig4','hplusc'),('sig3','hplusc')]+[(c,c) for c in CLASSES[1:]]+[('zero','st'),('enter','st')]}
        self.datasets['data']={'era':'E','process':'Data','xsec':'None'}
        self.shifts=required_object_shifts(self.cfg,YEAR)
        self.inventory={'workflow':'slim','coffea':[],'parquets':[],'expected_partitions':[],
                        'required_object_shifts':{YEAR:list(self.shifts)}}
        self.paths = {}
        for sample,ds in self.datasets.items():
            chunk=sample+'-chunk'; lfn='/store/'+sample+'.root'
            counts={}
            for shift in ['nominal']+self.shifts:
                n=0 if (sample=='zero' or (sample=='enter' and shift=='nominal') or (sample=='sig4' and shift=='CMS_scale_j_2022Down')
                        or shift not in ('nominal','CMS_scale_j_2022Up','CMS_scale_j_2022Down')) else 10
                counts[shift]=n
                if not n:continue
                event=np.arange(n,dtype=np.uint64)
                d={k:np.full(n,2. if shift=='CMS_scale_j_2022Up' else 1.,dtype=np.float32) for k in FEATURES}
                weight=np.array([2.,-1.]*5)
                d.update(event=event,run=np.ones(n,dtype=np.int64),luminosityBlock=np.ones(n,dtype=np.int64),
                         fold=event_folds(event),weight_nominal=weight,sample=[sample]*n,process=[ds['process']]*n)
                d.update(labels(ds['process'],groups,n))
                if shift=='nominal':d.update(weight_shape1Up=weight*1.1,weight_shape1Down=weight*.9)
                if sample=='sig4' and shift=='nominal':
                    d.update({f'weight_{FS_SHAPE}Up':weight*1.2,f'weight_{FS_SHAPE}Down':weight*.8})
                if self.route.scheme_of(sample):
                    genc=np.arange(n)%2
                    _,keep=chunk_sums(np.ones(n),genc,self.route.scheme_of(sample))
                    d.update(gen_routeb_cjet_multiplicity=genc,routeb_keep=keep)
                applied=sample=='vjets'
                if applied:d=apply_negrw(d,np.linspace(.2,.8,n),np.full(n,.1),'CMS_negrw_vjets' if shift=='nominal' else None)
                md=dict(processing_mode='legacy_slim',year=YEAR,features_hash='f',selection_hash='s',folds='5',
                        sample=sample,source_file=lfn,chunk=chunk,shift=shift,legacy_slim_schema_version='3',
                        signal_retention='inclusive_4fs_3fs',negrw_policy='applied_to_weights',
                        negrw_model_sha256='n',negrw_applied='true' if applied else 'false',routeb_stitching='r',
                        weight_variations=json.dumps(sorted(k[7:] for k in d if k.startswith('weight_') and k!='weight_nominal') if shift=='nominal' else []))
                path=self.root/(sample+'_'+shift+'.parquet')
                pq.write_table(pa.table(d).replace_schema_metadata({k.encode():v.encode() for k,v in md.items()}),path)
                self.inventory['parquets'].append(str(path));self.paths[sample,shift]=path
            entry=dict(sumw=10.,sumw2=10.,events_read=10,chunks_read=1,chunks={chunk},selected_events=counts['nominal'],
                       selected_events_by_shift=counts,evaluated_shifts={s:{chunk} for s in counts if s!='nominal'})
            if self.route.scheme_of(sample):
                sums,_=chunk_sums(np.ones(10),np.arange(10)%2,self.route.scheme_of(sample))
                entry['routeb_stitch']={chunk:json.dumps(record_payload(sums,sample,YEAR,chunk))}
            marker=self.root/(sample+'.coffea')
            save({'provenance':{'mode':{'legacy_slim'},'year':{YEAR},'features_hash':{'f'},'selection_hash':{'s'},'folds':{5},
                   'legacy_slim_schema_version':{3},'signal_retention':{'inclusive_4fs_3fs'},'negrw_policy':{'applied_to_weights'},
                   'negrw_model_sha256':{'n'},'routeb_stitching':{'r'}},
                   'samples':{sample:entry},'execution_checks':{'expected_entries':10,'processed_entries':10,'files':{sample:{lfn}}}},str(marker))
            self.inventory['coffea'].append(str(marker));self.inventory['expected_partitions'].append(
                {'marker':str(marker),'era':YEAR,'sample':sample,'lfns':[lfn]})

    def source(self):
        return SlimInputs(self.inventory,'slim',YEAR,self.cfg,self.datasets,'f','s','n','r')


class SlimPipeline(SlimFixture):

    def test_folds_arm_selection_data_exclusion_and_zero_markers(self):
        for arm in ['A','B']:
            info=prepare_split([self.source()],self.cfg,self.route,arm,self.root/arm,luminosities={YEAR:100.})
            self.assertEqual(info['signal_arm'],arm)
            self.assertEqual(info['schema_version'],2)
            for fold in range(5):
                seen={}
                for role in ['train','test']:
                    paths=(self.root/arm/f'model_{fold}'/(role+'.txt')).read_text().splitlines()
                    seen[role]=set()
                    for path in paths:
                        t=pq.read_table(path); samples=t['sample'].to_pylist();ev=t['event'].to_numpy()
                        self.assertNotIn('data',samples);self.assertNotIn('enter',samples)
                        self.assertTrue(np.all(event_folds(ev)==fold) if role=='test' else np.all(event_folds(ev)!=fold))
                        seen[role].update(zip(samples,ev.tolist()))
                        if arm=='A':self.assertNotIn('sig3',samples)
                        else:
                            for s,n in zip(samples,t['event'].to_numpy()):
                                if s=='sig4':self.assertEqual(n%2,0)
                                if s=='sig3':self.assertEqual(n%2,1)
                    self.assertFalse(seen['train'] & seen.get('test',set()))
            self.assertIn('zero',self.source().output['samples'])

    def test_all_shifts_template_and_negrw_normalization_parity(self):
        source=self.source();models=Scorer('B')
        out,report=score_slim(source,arm_config(self.cfg,'B'),self.route,'B',models,input_manifest_sha256='i')
        self.assertEqual(out['provenance']['mode'],{'run'})
        self.assertEqual(set(models.seen),set(range(5)))
        self.assertNotIn(FS_SHAPE+'Up',out['samples']['sig4']['templates']['base'])
        self.assertIn('nominal',out['samples']['enter']['templates']['base'])
        self.assertTrue(all(v.sum()==0 for v in out['samples']['enter']['templates']['base']['nominal']['counts'].values()))
        for shift in ['nominal','CMS_scale_j_2022Up','CMS_scale_j_2022Down']:
            table=pq.read_table(self.paths['vjets',shift]);weights=table['signed_weight_nominal'].to_numpy()
            x=np.column_stack([table[k].to_numpy() for k in FEATURES]);scores=Scorer('B').score(x,table['event'].to_numpy())
            direct=make_templates(scores,CLASSES,self.cfg.combine['channels'],[0.,.7,1.],{'nominal':weights},
                        table['negrw_score'].to_numpy(),table['negrw_std'].to_numpy() if shift=='nominal' else None)
            actual=out['samples']['vjets']['templates']['base']
            for var,rec in direct.items():
                key=var if shift=='nominal' else shift
                for ch in rec['counts']:
                    a,b=normalize_record(rec),normalize_record(actual[key])
                    np.testing.assert_allclose(a[ch][0],b[ch][0]);np.testing.assert_allclose(a[ch][1],b[ch][1])
        self.assertEqual(out['samples']['sig4']['sumw'],10.)
        self.assertEqual(out['samples']['sig4']['selected_events_by_shift']['CMS_scale_j_2022Down'],0)

    def test_root_card_readback_both_arms(self):
        import uproot
        for arm in ['A','B']:
            cfg=arm_config(self.cfg,arm);out,_=score_slim(self.source(),cfg,self.route,arm,Scorer(arm),input_manifest_sha256='i')
            with patch('scripts.combine.build_cards_from_templates.get_dataset_config',return_value=self.datasets), \
                 patch('scripts.combine.build_cards_from_templates.load_lumi',return_value=100.):
                card=write_cards(out,cfg,self.route,arm,YEAR,self.root/('cards'+arm),{})
            text=card.read_text();self.assertIn('rate_tt rateParam',text)
            self.assertNotIn('SR_hplusc_1cj',text)
            self.assertIn('CMS_negrw_vjets',text)
            self.assertEqual(FS_SHAPE in text,arm=='A')
            with uproot.open(card.parent/'templates.root') as f:
                for key in f.keys(cycle=False):
                    self.assertTrue(np.all(np.isfinite(f[key].values())))
                    self.assertTrue(np.all(np.isfinite(f[key].variances())))

    def test_missing_duplicate_corrupt_and_wrong_model_inputs_refused(self):
        original=deepcopy(self.inventory)
        self.inventory['parquets'].remove(str(self.paths['vjets','CMS_scale_j_2022Up']))
        with self.assertRaisesRegex(ValueError,'row coverage'):self.source()
        self.inventory=deepcopy(original);self.inventory['coffea'].append(self.inventory['coffea'][0])
        with self.assertRaisesRegex(ValueError,'duplicate'):self.source()
        self.inventory=deepcopy(original)
        path=self.paths['vjets','nominal'];t=pq.read_table(path)
        pq.write_table(t.set_column(t.schema.get_field_index('fold'),'fold',pa.array([4]*10)),path)
        with self.assertRaisesRegex(ValueError,'fold identity'):list(self.source().tables(self.route,'A'))
        pq.write_table(t,path)
        pq.write_table(t.set_column(t.schema.get_field_index('weight_nominal'),'weight_nominal',pa.array([99.]*10)),path)
        with self.assertRaisesRegex(ValueError,'weight contract'):list(self.source().tables(self.route,'A'))
        pq.write_table(t,path)
        with self.assertRaisesRegex(ValueError,'signal arm'):score_slim(self.source(),self.cfg,self.route,'A',Scorer('B'),input_manifest_sha256='i')
        md=dict(t.schema.metadata);md[b'negrw_model_sha256']=b'other'
        pq.write_table(t.replace_schema_metadata(md),path)
        with self.assertRaisesRegex(ValueError,'negrw_model_sha256'):self.source()


if __name__=='__main__':unittest.main()
