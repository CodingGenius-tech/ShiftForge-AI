"""CUDA synthetic training resume equivalence test."""
from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from src.deep_learning.training.checkpoint import CheckpointManager
from src.deep_learning.training.controller import TrainingController
from src.deep_learning.training.training_config import TrainingConfig, build_optimizer
from src.utils.experiment import ExperimentRun
from src.utils.reproducibility import configure_reproducibility

SEED = 44821
CONFIG = {"task":"synthetic_cuda_resume_equivalence","epochs":3,
          "batch_size":4,"learning_rate":0.02,"momentum":0.7,
          "weight_decay":0.0,"seed":SEED,"num_workers":0,"device":"cuda"}

def build_config():
    return TrainingConfig(epochs=3,batch_size=4,learning_rate=0.02,
                          momentum=0.7,weight_decay=0.0,seed=SEED,num_workers=0)

def build_loaders():
    source = torch.Generator().manual_seed(5588)
    x = torch.randn(20,6,generator=source)
    teacher = torch.tensor([[.2,-.4,.6,.1,-.3,.5],
                            [-.5,.3,-.2,.7,.4,-.1],
                            [.6,.2,-.5,-.3,.1,.4]])
    y = (x @ teacher.T).argmax(dim=1)
    ds = TensorDataset(x,y)
    train = DataLoader(ds,batch_size=4,shuffle=True,
                       generator=torch.Generator().manual_seed(778),num_workers=0)
    val = DataLoader(ds,batch_size=5,shuffle=False,num_workers=0)
    return train,val

def build_controller(run):
    config=build_config()
    model=nn.Sequential(nn.Linear(6,16),nn.Tanh(),nn.Dropout(p=.15),nn.Linear(16,3))
    optimizer=build_optimizer(model,config)
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=1,gamma=.9)
    manager=CheckpointManager(run.path/"checkpoints")
    controller=TrainingController(model=model,optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),config=config,experiment=run,
        checkpoint_manager=manager,device="cuda",scheduler=scheduler)
    return controller,model,optimizer,scheduler

def assert_nested_equal(testcase,left,right,path="root"):
    testcase.assertEqual(type(left),type(right),path)
    if isinstance(left,torch.Tensor):
        testcase.assertTrue(torch.equal(left.cpu(),right.cpu()),path)
    elif isinstance(left,dict):
        testcase.assertEqual(left.keys(),right.keys(),path)
        for key in left: assert_nested_equal(testcase,left[key],right[key],f"{path}.{key}")
    elif isinstance(left,(list,tuple)):
        testcase.assertEqual(len(left),len(right),path)
        for i,(a,b) in enumerate(zip(left,right)):
            assert_nested_equal(testcase,a,b,f"{path}[{i}]")
    else: testcase.assertEqual(left,right,path)

@unittest.skipUnless(torch.cuda.is_available(),"CUDA is not available")
class TestCUDATrainingResumeEquivalence(unittest.TestCase):
    def test_uninterrupted_and_resumed_cuda_runs_match(self):
        # cuBLAS configuration must be established before any CUDA initialization.
        configure_reproducibility(SEED, deterministic=True)
        torch.cuda.set_device(0)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ref_run=ExperimentRun.create(root,"cuda-reference",CONFIG)
            ref_controller,ref_model,ref_optimizer,ref_scheduler=build_controller(ref_run)
            ref_train,ref_val=build_loaders()
            ref_result=ref_controller.fit(ref_train,ref_val)
            torch.cuda.synchronize()
            ref_weights={k:v.detach().cpu().clone() for k,v in ref_model.state_dict().items()}
            ref_opt_state=ref_optimizer.state_dict()
            ref_sched_state=ref_scheduler.state_dict()

            configure_reproducibility(SEED,deterministic=True)
            interrupted=ExperimentRun.create(root,"cuda-interrupted",CONFIG)
            int_controller,_,_,_=build_controller(interrupted)
            int_train,int_val=build_loaders()
            original=interrupted.log_event
            raised={"value":False}
            def log_then_interrupt(event,details=None):
                original(event,details)
                if event=="epoch_completed" and details and details.get("epoch")==0 and not raised["value"]:
                    raised["value"]=True
                    raise KeyboardInterrupt("CUDA resume test interruption")
            with patch.object(interrupted,"log_event",side_effect=log_then_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    int_controller.fit(int_train,int_val)
            torch.cuda.synchronize()
            self.assertTrue(raised["value"])
            checkpoint=interrupted.path/"checkpoints"/"last.pt"
            self.assertTrue(checkpoint.is_file())

            resumed=ExperimentRun.resume(root,"cuda-interrupted",interrupted.run_id,config=CONFIG)
            controller,model,optimizer,scheduler=build_controller(resumed)
            train,val=build_loaders()
            result=controller.fit(train,val,resume_from=str(checkpoint))
            torch.cuda.synchronize()
            self.assertEqual(ref_result["history"],result["history"])
            self.assertEqual(result["epochs_completed"],3)
            for key,expected in ref_weights.items():
                self.assertTrue(torch.equal(expected,model.state_dict()[key].cpu()),f"Model differs: {key}")
            assert_nested_equal(self,ref_opt_state,optimizer.state_dict(),"optimizer_state")
            assert_nested_equal(self,ref_sched_state,scheduler.state_dict(),"scheduler_state")

if __name__=="__main__":
    unittest.main()
