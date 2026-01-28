@echo off
echo Starting Sign Language Translation Backend...
cd backend
call venv\Scripts\activate
python -m api.server
