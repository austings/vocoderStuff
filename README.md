
# Overview 

random vocal change stuff

-pitch changer
-vocoder
-modulated mic device

# Directions
1) make sure your system default microphone is set to the physical mic you want to use  

2) then install dependences  
```
sudo apt install python3 python3-pip portaudio19-dev pulseaudio-utils
```

3) navigate to the project folder, create a virtual environment  
```
python3 -m venv venv  
cd venv/bin/  
source activate  
cd ../..  
```

4) install the requirements  ```  
pip install -r requirements.txt```  

5) run the script ```  
python3 modulated_mic.py ```  

6) Then you can select modulated mic in discord or whatever app you want
