import sys
import uvicorn

if __name__ == '__main__':
    # 서버 실행 전 NumPy-PyTorch 연동 확인
    import numpy as np
    import torch
    try:
        torch.from_numpy(np.zeros(1, dtype=np.float32)).numpy()
    except Exception as e:
        print(
            f'NumPy-PyTorch 연동 실패: {e}\nNumPy {np.__version__}, PyTorch {torch.__version__}\nPython 3.9~3.12: python -m pip install --force-reinstall numpy==1.26.4',
            file=sys.stderr
        )
        sys.exit(1)
    uvicorn.run('app:app', host='127.0.0.1', port=8000)
