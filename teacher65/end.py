"""Use unchanged 6.2 through 6.5 runtime with the saved 5.6 intermediate results."""
from pathlib import Path
import sys,os,time,gc
R=Path(__file__).resolve().parent
os.chdir(R.parent)
sys.path.insert(0,str(R.parent/'stage6/experiments65'))
import run_image as final
import add_masks as addon
from functools import lru_cache
addon.load_model=final.load_model=lru_cache(None)(final.load_model)
final.load=lru_cache(None)(final.load)
final.network=lru_cache(None)(final.network)
final.load_repair=lru_cache(None)(final.load_repair)
start=time.monotonic()
target=int(sys.argv[1])
while time.monotonic()-start<5400:
    for ready in sorted((R/'up').glob('*/ready')):
        src=Path(ready.read_text('utf8'))
        folder=ready.parent
        dest=R/'result'/src.stem
        if (dest/'result.json').exists():continue
        t=time.monotonic()
        if not (folder/'added.json').exists():addon.apply(src,folder/'base56',folder/'field.png',folder)
        final.single(src,dest,folder)
        print(src.stem,round(time.monotonic()-t,1),flush=True)
        gc.collect()
    if len(list((R/'result').glob('*/result.json')))>=target:break
    time.sleep(2)
