import tempfile
from pathlib import Path
import unittest
import importlib.util
if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("optional PyTorch is not installed")
from unittest.mock import patch
import torch
from maexp.models.taskexp import TaskExpModel, loss_terms
from maexp.models.checkpoint import export_actor, load_actor


def batch():
    return dict(images=torch.randn(2,3,3,128,128),neighbor_indices=torch.tensor([[[1,2],[0,2],[0,1]]]*2),
      neighbor_valid=torch.ones(2,3,2,dtype=torch.bool),gt=torch.zeros(2,3,3,128,128),
      gt_mask=torch.ones(2,3,3,128,128),state_target=torch.ones(2,3,2)*.5,
      region_target=torch.ones(2,3,dtype=torch.long),point_target=torch.zeros(2,3,2),
      training_mask=torch.tensor([[True,False,True],[True,False,False]]),clipped=torch.zeros(2,3,dtype=torch.bool))

class ModelTests(unittest.TestCase):
    def test_gradients_and_export_roundtrip(self):
        torch.manual_seed(4)
        model=TaskExpModel(decoder_depth=1)
        data=batch()
        outputs=model(data)
        sums,counts=loss_terms(outputs,data)
        sum(sums[k]/counts[k].clamp_min(1) for k in sums).backward()
        for p in [model.actor.patch_embed.proj.weight,model.actor.to_local_state.weight,model.decoder_pred.weight]:
            self.assertTrue(torch.isfinite(p.grad).all()); self.assertGreater(p.grad.abs().sum().item(),0)
        self.assertEqual(counts['state'].item(),3)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'actor.pt'
            export_actor(path,model.actor,{'fit_map':True,'training_scene':'maze'})
            loaded,meta=load_actor(path)
            self.assertEqual(meta['input_contract']['fit_map'],True)
            model.eval(); loaded.eval()
            flat=data['images'].flatten(0,1)
            idx=(data['neighbor_indices']+torch.arange(2)[:,None,None]*3).flatten(0,1)
            valid=data['neighbor_valid'].flatten(0,1)
            with torch.no_grad():
                torch.testing.assert_close(model.actor(flat,idx,valid),loaded(flat,idx,valid),rtol=0,atol=0)
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
            self.assertTrue(model.actor.patch_embed.proj.weight.requires_grad)

    def test_native_load_without_safe_globals_and_without_rng_side_effects(self):
        model=TaskExpModel(decoder_depth=1)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'actor.pt'
            export_actor(path,model.actor,{'fit_map':True})
            state=torch.get_rng_state().clone()
            with patch.object(torch.serialization,'safe_globals',None,create=True):
                load_actor(path)
            torch.testing.assert_close(torch.get_rng_state(),state,rtol=0,atol=0)

    def test_taskexp_checkpoint_import_and_unknown_keys(self):
        import argparse
        from maexp.models.checkpoint import read_checkpoint
        model=TaskExpModel(decoder_depth=1)
        weights={key[6:] if key.startswith('actor.') else key: value
                 for key,value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'original.pth'
            torch.save({'model':weights,'args':argparse.Namespace(epochs=20)},path)
            actor,meta=load_actor(path)
            self.assertEqual(meta['format'],'taskexp_legacy')
            self.assertEqual(actor.region_threshold,100.)
            for key,value in model.actor.state_dict().items():
                torch.testing.assert_close(actor.state_dict()[key],value,rtol=0,atol=0)
            weights['unknown.weight']=torch.ones(1)
            bad=Path(tmp)/'invalid.pth';torch.save({'model':weights},bad)
            with self.assertRaisesRegex(ValueError,'Unknown TaskExp'):
                read_checkpoint(bad)

    def test_batch_neighbors_do_not_mix_and_empty_targets_are_finite(self):
        model=TaskExpModel(decoder_depth=1).eval(); data=batch()
        with torch.no_grad():
            before=model(data)['actions'][:3].clone()
            data['images'][1]+=10
            torch.testing.assert_close(before,model(data)['actions'][:3],rtol=0,atol=0)
        data['training_mask'][:]=False
        sums,counts=loss_terms(model(data),data)
        loss=sum(sums.values()); self.assertEqual(loss.item(),0.); loss.backward()
        self.assertTrue(all(v.item()==0 for v in counts.values()))

if __name__=='__main__':unittest.main()
