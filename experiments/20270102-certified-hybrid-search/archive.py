"""Make deterministic, inspectable ZIP archives from full raw data files."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from experiment import SIZES,MODES
p=Path(__file__).resolve().parent
for mode in MODES:
    names=[f'{t}_{n}_{mode}.{ext}' for n in SIZES for t,ext in [('search','csv'),('hold','csv'),('states','json')]]
    with ZipFile(p/f'raw_{mode}.zip','w',compression=ZIP_DEFLATED,compresslevel=9) as z:
        for name in names:
            info=ZipInfo(name,date_time=(2027,1,2,0,0,0))
            info.compress_type=ZIP_DEFLATED
            info.external_attr=0o644<<16
            z.writestr(info,(p/name).read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=9)
    with ZipFile(p/f'raw_{mode}.zip') as z:
        assert z.testzip() is None
        assert all(z.read(name)==(p/name).read_bytes() for name in names)
        print(mode,len(names),'files, verified',(p/f'raw_{mode}.zip').stat().st_size,'bytes')
