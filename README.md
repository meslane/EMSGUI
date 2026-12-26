# Virtual Environment
The setup.bat script will create a python virtual environment for you if one does not already exist. To activate the virtual environment, run `.\emsgui\Scripts\activate.ps1`. If you get an error saying that windows has disabled script exectution, simply run `powershell.exe -ExecutionPolicy Bypass -File .\emsgui\Scripts\activate.ps1`.

Do later deactivate the virtual environment, simply run `deactivate` from the terminal inside the environment.

# OpenEMS Install
Follow the intstructions on this page to install OpenEMS: https://docs.openems.de/en/stable/install/package.html#install-readymade-windows-package-src 

Then, to set up the python interface: https://docs.openems.de/en/stable/install/manual_install.html#python-windows-install 

# Dependancies
Every time you add a dependancy in the process of development, be sure to track it by running: `pip freeze --exclude openEMS > requirements.txt` while you are in the emsgui virtual environment.