"""Download author-deposited PALM archive with checked ranges and official MD5."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,shutil,time
import requests

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'work/external_palm_v1';DATA=ROOT/'data/external/palm'


def main():
    WORK.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    metadata=requests.get('https://api.figshare.com/v2/articles/21299148',timeout=30);metadata.raise_for_status();info=metadata.json()
    (WORK/'official_metadata.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    item=next(f for f in info['files'] if f['name']=='PALM.zip');url=item['download_url'];size=item['size'];target=DATA/'PALM.zip'
    if target.exists() and target.stat().st_size==size and hashlib.file_digest(target.open('rb'),'md5').hexdigest()==item['computed_md5']:
        print('Verified existing official archive',target,flush=True);return
    probe=requests.get(url,headers={'Range':'bytes=0-1023'},timeout=40,stream=True)
    status=probe.status_code;content_range=probe.headers.get('Content-Range','');probe.close()
    print('Official archive',size,'bytes; range probe',status,content_range,flush=True)
    if status!=206 or content_range!=f'bytes 0-1023/{size}':raise RuntimeError('Server did not confirm byte-range support')
    chunk=16*1024**2;parts=WORK/'download_parts';parts.mkdir(exist_ok=True);jobs=[]
    for n,start in enumerate(range(0,size,chunk)):
        end=min(size-1,start+chunk-1);path=parts/f'{n:04d}.part'
        if path.exists() and path.stat().st_size==end-start+1:continue
        jobs.append((n,start,end,path))
    start_time=time.perf_counter()
    def fetch(job):
        n,start,end,path=job
        for attempt in range(4):
            try:
                response=requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(20,60))
                response.raise_for_status()
                if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}' or len(response.content)!=end-start+1:
                    raise RuntimeError('Incorrect range body')
                temporary=path.with_suffix('.writing');temporary.write_bytes(response.content);temporary.replace(path)
                return n
            except Exception:
                if attempt==3:raise
                time.sleep(1+attempt)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(fetch,job) for job in jobs]
        for count,future in enumerate(as_completed(futures),1):
            future.result()
            if count%4==0 or count==len(jobs):print('Downloaded chunks',count,'/',len(jobs),'seconds',round(time.perf_counter()-start_time,1),flush=True)
    temporary=target.with_suffix('.zip.partial');digest=hashlib.md5()
    with temporary.open('wb') as output:
        for n,start in enumerate(range(0,size,chunk)):
            path=parts/f'{n:04d}.part'
            with path.open('rb') as source:
                while block:=source.read(1024**2):output.write(block);digest.update(block)
    if digest.hexdigest()!=item['computed_md5']:raise RuntimeError('Official archive MD5 mismatch')
    temporary.replace(target)
    (WORK/'download_verified.json').write_text(json.dumps(dict(source=info['url_public_html'],doi=info['doi'],bytes=size,md5=digest.hexdigest(),
          official_file_id=item['id'],license=info['license'],path=str(target),sha256=hashlib.file_digest(target.open('rb'),'sha256').hexdigest()),indent=2),encoding='utf8')
    print('Official archive MD5 verified',target,flush=True)


if __name__=='__main__':main()
