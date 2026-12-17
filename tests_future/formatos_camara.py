from pathlib import Path
import cv2 as cv, csv, json, zlib, time, statistics, datetime
def config(cap,fmt):
    for prop,value in [(3,640),(4,480),(5,30),(6,cv.VideoWriter_fourcc(*fmt))]:
        if not cap.set(prop,value):
            raise RuntimeError((prop,value))
    return info(cap,fmt)
def info(cap,fmt):
    actual=int(cap.get(6)).to_bytes(4,'little').decode()
    assert actual==fmt and (cap.get(3),cap.get(4))==(640,480)
    return dict(formato=actual, fps_solicitados=30,fps_declarados=cap.get(5),ancho=cap.get(3),alto=cap.get(4),exposicion=cap.get(15),auto=cap.get(21),backend=cap.getBackendName())
if __name__=='__main__':
    out=Path(__file__).resolve().parents[1]/'logs'/'prueba_camara'/datetime.datetime.now().strftime('formatos_%Y%m%d_%H%M%S')
    out.mkdir(parents=True)
    print(out,flush=True)
    summary=[]
    for n,fmt in enumerate(['YUY2','MJPG','MJPG','YUY2'],1):
        cap=cv.VideoCapture(0,cv.CAP_DSHOW)
        try:
            config(cap,fmt)
            rows=[]
            for i in range(-25,100):
                ok,img=cap.read()
                t=time.perf_counter()
                assert ok and img.shape[:2]==(480,640)
                sig=zlib.crc32(img)
                if i>=0:rows.append((i,1000*(t-prev),int(sig==last)))
                prev,last=t,sig
            stats=info(cap,fmt)
            stats.update(serie=n,periodo_ms=statistics.mean(x[1] for x in rows),iguales=sum(x[2] for x in rows))
            stats['hz']=1000/stats['periodo_ms']
            print(stats,flush=True)
            summary.append(stats)
            with (out/f'{n}_{fmt}.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['i','intervalo_ms','igual'])
                w.writerows(rows)
            (out/'resumen.json').write_text(json.dumps(summary,indent=2))
        finally:cap.release()
