"""Get a CC-BY mirror of the original IDRiD localization ZIP, with supplied MD5."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,time,requests
ROOT=Path(__file__).resolve().parents[1];WORK=ROOT/'work/balanced_centers_v1';DATA=ROOT/'data/external/idrid_official_test'


def main():
    metadata=json.loads((WORK/'idrid_mirror_metadata.json').read_text(encoding='utf8'))
    item=next(r for r in metadata['files'] if r['key']=='C. Localization.zip');url=item['links']['self'];size=item['size'];md5=item['checksum'].split(':')[1]
    DATA.mkdir(parents=True,exist_ok=True);target=DATA/'C. Localization.zip'
    if target.exists() and target.stat().st_size==size and hashlib.file_digest(target.open('rb'),'md5').hexdigest()==md5:
        print('Existing mirror ZIP verified',flush=True);return
    parts=WORK/'idrid_download_parts';parts.mkdir(exist_ok=True);chunk=8*1024**2;jobs=[]
    probe=requests.get(url,headers={'Range':'bytes=0-1023'},stream=True,timeout=40);status=probe.status_code;headers=dict(probe.headers);probe.close()
    print('IDRiD ZIP range probe',status,headers.get('Content-Range'),flush=True)
    if status!=206:
        response=requests.get(url,stream=True,timeout=(30,90));response.raise_for_status();done=0;start=time.perf_counter()
        with target.with_suffix('.partial').open('wb') as f:
            for body in response.iter_content(1024**2):
                f.write(body);done+=len(body)
                if done//(16*1024**2)!=(done-len(body))//(16*1024**2):print('IDRiD download',done,'/',size,'seconds',round(time.perf_counter()-start,1),flush=True)
        target.with_suffix('.partial').replace(target)
    else:
        for n,start in enumerate(range(0,size,chunk)):
            end=min(size-1,start+chunk-1);path=parts/f'{n:03d}.part'
            if not path.exists() or path.stat().st_size!=end-start+1:jobs.append((n,start,end,path))
        def fetch(job):
            n,start,end,path=job
            for trial in range(4):
                try:
                    r=requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(30,90));r.raise_for_status()
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}' or len(r.content)!=end-start+1:raise RuntimeError('Invalid range response')
                    path.write_bytes(r.content);return n
                except Exception:
                    if trial==3:raise
                    time.sleep(trial+1)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for f in as_completed([pool.submit(fetch,j) for j in jobs]):print('IDRiD part',f.result()+1,'/',(size+chunk-1)//chunk,flush=True)
        with target.open('wb') as out:
            for n in range((size+chunk-1)//chunk):out.write((parts/f'{n:03d}.part').read_bytes())
    assert target.stat().st_size==size and hashlib.file_digest(target.open('rb'),'md5').hexdigest()==md5
    record=dict(mirror='https://zenodo.org/records/17219542',original='https://idrid.grand-challenge.org/Data/',
                original_doi='10.21227/H25W98',mirror_doi='10.5281/zenodo.17219542',license='CC BY 4.0',
                size=size,md5=md5,sha256=hashlib.file_digest(target.open('rb'),'sha256').hexdigest(),path=str(target))
    (WORK/'idrid_download_verified.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8');print('IDRiD original-format ZIP checksum passed',flush=True)


if __name__=='__main__':main()
