$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
python -c "import torch, torchvision, streamlit; print('Torch:', torch.__version__, 'Torchvision:', torchvision.__version__, 'CUDA:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw "Install Streamlit in the existing compatible CNN Python environment first." }
python -m streamlit run app.py
