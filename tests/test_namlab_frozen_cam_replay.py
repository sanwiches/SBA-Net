"""No real Torch required: source isolation, exact recipes and comparison semantics."""
import ast
import hashlib
import json
import subprocess
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools/namlab"))
from frozen_cam_replay import (selected_definitions, normalizer_from_source,
                               cam_definition_without_bootstrap, compare_arrays)


class ReplayContracts(unittest.TestCase):
    def test_normalizer_does_not_execute_top_level_code(self):
        source="raise RuntimeError('must not execute')\nclass Normalize:\n def __init__(self,mean,std): self.mean,self.std=mean,std\n def __call__(self,x): return (x-self.mean)/self.std\n"
        cls=normalizer_from_source(source)
        np.testing.assert_array_equal(cls(np.array([1]),np.array([2]))(np.array([5])), [2])

    def test_only_pretrained_bootstrap_is_replaced(self):
        source="class CAM:\n def __init__(self):\n  self.net=ResNet50.resnet50(pretrained=True,strides=(2,2,2,1))\n def infer(self,x): return x+1\n"
        original=selected_definitions(source,{"CAM"})
        altered=cam_definition_without_bootstrap(source)
        before=ast.dump(original);after=ast.dump(altered)
        self.assertEqual(before.replace("Constant(value=True)","Constant(value=False)",1),after)
        self.assertIn("strides",after)

    def test_ambiguous_or_changed_backbone_fails(self):
        for source in ["class CAM:\n pass\n",
                       "class CAM:\n def __init__(self): self.x=ResNet50.resnet50(pretrained=False)\n"]:
            with self.assertRaises(ValueError):cam_definition_without_bootstrap(source)

    def test_missing_or_decorated_definition_fails(self):
        for source in ["pass", "@decorator\nclass Normalize: pass"]:
            with self.assertRaises(ValueError):normalizer_from_source(source)

    def test_current_and_historical_recipes_are_different(self):
        current="class Normalize:\n def __init__(self,mean,std): self.mean,self.std=mean,std\n def __call__(self,x): return (np.asarray(x,dtype=np.float32)/np.float32(255)-self.mean)/self.std\n"
        old=current.replace("np.asarray(x,dtype=np.float32)/np.float32(255)","x")
        x=np.array([[[255,128,0]]],np.uint8);mean=np.array([.3,.4,.5]);std=np.array([.1,.1,.1])
        a=normalizer_from_source(current)(mean,std)(x)
        b=normalizer_from_source(old)(mean,std)(x)
        np.testing.assert_allclose(a,(x.astype(np.float32)/255-mean)/std)
        np.testing.assert_allclose(b,(x-mean)/std)
        self.assertGreater(float(b[0,0,0]),1000)

    def test_comparison_reports_tolerance_without_claiming_exactness(self):
        a=np.array([[[0.,.3,.5]]],np.float32);b=a.copy();b[0,0,2]+=1e-5
        result=compare_arrays(a,b,1e-4,1e-4)
        self.assertTrue(result["allclose"]);self.assertFalse(result["exact_equal"])
        self.assertEqual(result["pixels_different_gt030"],0)

    def test_zero_matches_are_valid_but_not_segmentation_quality(self):
        result=compare_arrays(np.zeros((1,3,4)),np.zeros((1,3,4)),1e-4,1e-4)
        self.assertTrue(result["exact_equal"]);self.assertEqual(result["max_absolute_difference"],0)
        self.assertNotIn("accuracy",result)

    def test_actual_git_recipes_are_hash_locked_and_match_formulas(self):
        root=Path(__file__).resolve().parents[1]
        cfg=json.loads((root/"config/namlab/cam_replay.json").read_text(encoding="utf-8"))
        x=np.array([[[255,128,0]]],np.uint8);mean=np.array([.3,.4,.5]);std=np.array([.1,.1,.1])
        for recipe in cfg["recipes"]:
            raw=subprocess.check_output(["git","--no-optional-locks","show",recipe["commit"]+":"+recipe["path"]],cwd=root)
            self.assertEqual(hashlib.sha256(raw).hexdigest(),recipe["sha256"])
            value=normalizer_from_source(raw.decode("utf-8-sig"))(mean,std)(x).astype(np.float32)
            expected=((x.astype(np.float32)/255-mean)/std) if recipe["name"]=="current_normfix" else ((x-mean)/std)
            np.testing.assert_array_equal(value,expected.astype(np.float32))

    def test_actual_cam_has_exactly_one_bootstrap_change(self):
        root=Path(__file__).resolve().parents[1]
        source=(root/"model/networks/resnet50_cam.py").read_text(encoding="utf-8-sig")
        original=ast.dump(selected_definitions(source,{"CAM"}))
        patched=ast.dump(cam_definition_without_bootstrap(source))
        self.assertEqual(original.replace("Constant(value=True)","Constant(value=False)",1),patched)
        backbone=(root/"model/backbone/ResNet50.py").read_text(encoding="utf-8-sig")
        isolated=selected_definitions(backbone,{"conv3x3","conv1x1","BasicBlock","Bottleneck","ResNet","resnet50"})
        self.assertTrue(all(isinstance(n,(ast.FunctionDef,ast.ClassDef)) for n in isolated.body))
        compile(isolated,"<backbone definitions>","exec")

    def test_bad_shape_or_nonfinite_comparison_fails(self):
        for candidate in [np.zeros((3,4)),np.full((1,3,4),np.nan)]:
            with self.assertRaises(ValueError):compare_arrays(candidate,np.zeros((1,3,4)),1e-4,1e-4)


if __name__=="__main__":
    unittest.main()
