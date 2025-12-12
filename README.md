make sure your system default microphone is set to the physical mic you want to use

then install dependences
sudo apt install python3 python3-pip portaudio19-dev pulseaudio-utils

in this folder, create a virtual environment
python3 -m venv venv
cd venv/bin/
source activate
cd ../..

install the requirements
pip install -r requirements.txt

run the script
python3 modulated_mic.py

Then you can select modulated mic in discord or whatever app you want


random vocal change stuff

-pitch changer
-vocoder
-modulated mic device