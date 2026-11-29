import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import awkward as ak
import numpy as np
from analysis.processors.base import BaseProcessor
from analysis.stitching.hplusc_routeb import RouteBConfig,chunk_sums
from analysis.stitching.slim_ab import arm_mask

class InclusiveAB(unittest.TestCase):
 def config(self):return RouteBConfig.from_block({'4FS':['HplusCharm_4FS_HToWWTo2L2Nu'],'3FS':['HplusCharm_3FS_HToWW'],'defer_selection':True})
 def test_offline_arms_and_signed_weight_sums(self):
  cfg=self.config();n=np.array([0,1,2,0]);w=np.array([3.,-2.,5.,1.])
  for sample,scheme in cfg.datasets.items():
   sums,keep=chunk_sums(w,n,scheme)
   cols={'event':np.arange(4),'gen_routeb_cjet_multiplicity':n,'routeb_keep':keep}
   a=arm_mask(sample,cols,cfg,'A');b=arm_mask(sample,cols,cfg,'B')
   np.testing.assert_array_equal(a,np.full(4,scheme=='4FS'));np.testing.assert_array_equal(b,n==0 if scheme=='4FS' else n>=1)
   self.assertEqual(w[b].sum(),sums.kept.sumw);self.assertEqual(w.sum(),sums.full.sumw)
 def test_bad_or_missing_stitch_columns_raise(self):
  cfg=self.config();cols={'event':np.arange(2),'gen_routeb_cjet_multiplicity':np.array([0,1]),'routeb_keep':np.array([True,False])}
  self.assertTrue(arm_mask('background',{'event':np.arange(2)},cfg,'A').all())
  with self.assertRaises(ValueError):arm_mask('background',cols,cfg,'union')
  with self.assertRaises(KeyError):arm_mask('HplusCharm_4FS_HToWWTo2L2Nu',{'event':np.arange(2)},cfg,'B')
  with self.assertRaises(ValueError):arm_mask('HplusCharm_3FS_HToWW',cols,cfg,'B')
  with self.assertRaises(ValueError):RouteBConfig.from_block({'4FS':['s4'],'3FS':['s3'],'defer_selection':'true'})
 def test_deferred_processing_keeps_all_events_but_records_true_kept_sums(self):
  sample='HplusCharm_4FS_HToWWTo2L2Nu';cfg=self.config();n=np.array([0,1,2,0]);w=np.array([3.,-2.,5.,1.])
  ev=ak.Array({'event':np.arange(4),'genWeight':w},behavior={'__events_factory__':SimpleNamespace(_partition_key='chunk')})
  # Lightweight array wrapper keeps NanoEvents metadata/field-write semantics.
  class Events:
   metadata={'dataset':sample};behavior=ev.behavior
   def __init__(self,a):self.a=a
   def __len__(self):return len(self.a)
   def __getattr__(self,k):return getattr(self.a,k)
   def __setitem__(self,k,v):self.a[k]=v
   def __getitem__(self,k):return Events(self.a[k])
  events=Events(ev);seen=[]
  p=BaseProcessor('hww_legacy_slim_ab','2022postEE','parquet','/tmp/unused-ab',mode='train')
  p.process_shift=lambda e,sh:seen.append((len(e),np.asarray(e.routeb_keep),np.asarray(e.gen_routeb_cjet_multiplicity))) or {}
  sums,keep=chunk_sums(w,n,'4FS')
  with patch('analysis.stitching.hplusc_routeb.event_sums',return_value=(sums,keep,n)),patch('analysis.processors.base.object_corrector_manager',side_effect=lambda **kw:(kw['events'],[({},None),({},'jUp')])),patch('analysis.processors.base.update',side_effect=lambda e,c:e):out=p.process(events)
  self.assertEqual([x[0] for x in seen],[4,4])
  for _,k,nn in seen:np.testing.assert_array_equal(k,keep);np.testing.assert_array_equal(nn,n)
  entry=out['samples'][sample];self.assertEqual(entry['sumw'],w.sum())
  rec=json.loads(entry['routeb_stitch']['chunk']);self.assertEqual(rec['sums']['kept']['sumw'],w[keep].sum())
  self.assertEqual(out['provenance']['signal_retention'],{'inclusive_4fs_3fs'})
  self.assertEqual(out['provenance']['legacy_slim_schema_version'],{3})
 def test_alternative_selection_signature_matches_inclusive_nominal(self):
  from analysis.workflows.config import WorkflowConfigBuilder
  from analysis.features.hww import signature,selection_signature
  a=WorkflowConfigBuilder('hww_legacy_slim_ab').build_workflow_config()
  b=WorkflowConfigBuilder('hww_legacy_slim_ab_hdamp').build_workflow_config()
  self.assertEqual(signature(a),signature(b));self.assertEqual(selection_signature(a),selection_signature(b))
 def test_run_on_inclusive_workflow_needs_an_explicit_arm(self):
  from analysis.processing_modes import validate
  from analysis.workflows.config import WorkflowConfigBuilder
  cfg=WorkflowConfigBuilder('hww_legacy_slim_ab').build_workflow_config()
  with self.assertRaisesRegex(ValueError,'needs --arm'):validate(cfg,'run',5,year='2022postEE',workflow='hww_legacy_slim_ab')
  # no --model_manifest: the workflow YAML entry for the arm (the stale 13 Nov model) is used
  models=validate(cfg,'run',5,year='2022postEE',arm='A',workflow='hww_legacy_slim_ab')
  self.assertIn('retrain',models.stale)
  with self.assertRaisesRegex(ValueError,'does not score a model'):validate(cfg,'train',5,arm='A',workflow='hww_legacy_slim_ab')
  other=WorkflowConfigBuilder('hww_routeb_3fs4fs').build_workflow_config()
  with self.assertRaisesRegex(ValueError,'only to inclusive'):validate(other,'run',5,year='2022postEE',arm='A',workflow='hww_routeb_3fs4fs')
 def test_run_applies_the_arm_in_the_job(self):
  sample='HplusCharm_4FS_HToWWTo2L2Nu'
  for arm,scheme,want in (('A','4FS',[True]*4),('A','3FS',[False]*4),('B','4FS',None),('B','3FS',None)):
   n=np.array([0,1,0,2]);w=np.array([1.,2.,3.,4.]);ev={'genWeight':w,'event':np.arange(4)}
   class Events:
    def __init__(s,a):s.a=dict(a);s.metadata={'dataset':sample,'filename':'f'};s.behavior={'__events_factory__':type('F',(),{'_partition_key':'chunk'})()}
    def __len__(s):return len(s.a['event'])
    def __getattr__(s,k):return s.a[k]
    def __setitem__(s,k,v):s.a[k]=v
    def __getitem__(s,m):return Events({k:np.asarray(v)[m] for k,v in s.a.items()})
   p=BaseProcessor.__new__(BaseProcessor)
   p.mode,p.arm,p.year,p.folds='run',arm,'2022postEE',5
   from analysis.stitching.hplusc_routeb import RouteBConfig
   p._routeb=RouteBConfig.from_workflow('hww_legacy_slim_ab');p._routeb_provenance=None;p._models=None
   p._feature_hash=p._selection_hash='h';p.workflow_config=type('C',(),{'negrw':None,'corrections_config':{}})()
   p._routeb_scheme=lambda d:(scheme,sample);p._alternatives=set()
   seen=[]
   sums,keep=chunk_sums(w,n,scheme)
   with patch('analysis.stitching.hplusc_routeb.event_sums',return_value=(sums,keep,n)),patch('analysis.processors.base.object_corrector_manager',side_effect=lambda **kw:(kw['events'],[({},None)])),patch('analysis.processors.base.update',side_effect=lambda e,c:e),patch('analysis.sinks.hww.dataset_info',return_value=(sample,{})),patch('analysis.filesets.utils.get_dataset_config',return_value={}):
    p.process_shift=lambda e,sh:seen.append(np.asarray(e.event)) or {}
    out=p.process(Events(ev))
   expected=np.arange(4)[np.asarray(want if want is not None else keep)]
   np.testing.assert_array_equal(seen[0],expected)
   self.assertEqual(out['samples'][sample]['sumw'],w.sum())
   self.assertEqual(out['provenance']['signal_arm'],{arm})

if __name__=='__main__':unittest.main()
