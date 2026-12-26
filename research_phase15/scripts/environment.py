from common import *
import platform,sys,shutil,subprocess
import torch,torchvision,scipy,sklearn,matplotlib,PIL
def command(args):
    try:return subprocess.run(args,cwd=W,capture_output=True,text=True,timeout=20).stdout.strip()
    except Exception as e:return str(e)
env=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__,pillow=PIL.__version__,cuda_runtime=torch.version.cuda,cuda_available=torch.cuda.is_available(),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,disk_free_bytes=shutil.disk_usage(W).free,git_status=command(['git','status','--short','--branch']),gpu_snapshot=command(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu','--format=csv,noheader']),note='GPU utilization and memory are a post-run snapshot, not peak training measurements.')
dump(R/'environment.json',env)
lock=json.loads((W/'research_phase11/FINAL_TEST_LOCK.json').read_text(encoding='utf-8-sig'))
p=W/'research_phase10/checkpoints/Swin_full_51_s7512.pt'
audit=dict(checkpoint=str(p),sha256=sha(p),expected='ede3049c27585dc9b59c38b76b5f085d9c6efaec6909126c406d54eab9158f03',official_reference_images=122380,official_reference_accuracy=.95375,official_reference_macro_f1=.95240,official_reference_source='Phase 11 frozen evaluation, reused as historical context',official_previously_examined=True,official_used_for_selection=False,phase13_source='Not found in workspace',phase14='Prior uncertainty and evaluation artifacts reviewed',phase1_12='Existing manifests, checkpoints, metrics and protocol artifacts inspected; Phase 10 saved logits and Phase 11 lock reused',original_files_modified=False)
assert audit['sha256']==audit['expected']
dump(R/'audit.json',audit)
