import sys, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
p = ROOT / "g14/runs/pe_linear_g14_448_seed42_epoch1/pe_g14_linear_seed42_epoch1.pt"
ck = torch.load(p, map_location='cpu', weights_only=True)
print('schema', ck.get('schema_version'), 'kind', ck.get('checkpoint_kind'))
print('head keys', {k: tuple(v.shape) for k, v in ck['head_state_dict'].items()})
md = ck.get('metadata', {})
print('pe', md.get('pe_metadata', {}).get('model_name'), md.get('pe_metadata', {}).get('weights_sha256')[:12], 'feature_dim', md.get('pe_metadata', {}).get('feature_dim'))
print('progress', ck.get('progress', {}).get('optimizer_updates'), ck.get('progress', {}).get('epoch_complete'))
print('trainable_params', ck.get('trainable_parameter_count'))
