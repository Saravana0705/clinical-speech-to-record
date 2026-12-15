"""One GPU process per chunk. No reference transcript access."""
import sys,time
from pathlib import Path
from importlib.metadata import version
import run_asr_parakeet_development as base

def main():
    audio,request,out=map(Path,sys.argv[1:]);spec=base.read(request)
    base.require(base.sha(audio)==spec['chunk_sha256'],'Audio hash mismatch')
    import torch
    import nemo.collections.asr as nemo_asr
    from huggingface_hub import hf_hub_download
    base.require(torch.cuda.is_available() and torch.cuda.device_count()==1,'Single GPU required')
    base.require(torch.__version__=='2.11.0+cu130' and version('nemo_toolkit')=='3.0.0','Runtime mismatch')
    ck=Path(hf_hub_download(repo_id=base.MODEL,filename='parakeet-tdt-0.6b-v2.nemo',revision=base.REV))
    start=time.perf_counter();model=nemo_asr.models.ASRModel.restore_from(restore_path=str(ck),map_location=torch.device('cpu')).to('cuda:0').float().eval();torch.cuda.synchronize();load=time.perf_counter()-start
    base.require(next(model.parameters()).dtype==torch.float32 and next(model.parameters()).is_cuda,'Model precision/device mismatch')
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    with torch.inference_mode():h=model.transcribe(audio=[str(audio)],batch_size=1,return_hypotheses=True,timestamps=True,num_workers=0,verbose=True)[0]
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    base.atomic(out,dict(**spec,model_id=base.MODEL,model_revision=base.REV,precision='float32',model_load_seconds=load,inference_seconds=elapsed,peak_gpu_memory_gib=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gpu_memory_gib=torch.cuda.max_memory_reserved()/1024**3,text=h.text,timestamps={k:h.timestamp[k] for k in ('word','segment')},environment=dict(torch=torch.__version__,nemo=version('nemo_toolkit'),gpu=torch.cuda.get_device_name(0),weights_sha256=base.sha(ck))))
if __name__=='__main__':main()
