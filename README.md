Place the contents of this project in a folder named "brigid" or rename the downloaded folder. Keep the folder where you are going to use it because the next step creates a python venv.
Run the file run_brigid.bat and wait for venv creation and dependancies installation to complete.
download your piper choice of voice files .onnx and their companion .json files, place them in piper-files folder.
Run your own LLM using the ip address and port matching the settings in Brigid.py and the alias etc..  or alter the settings to match your existing LLM ip:port:alias 

open the first cmd in the root of the folder and activate the venv.
run python ALPHA_ONE_PROXY.py    << alter the settings if you altered the LLM port above so they match your changes.  They match each other by default without altering.
open a second cmd in the root of the folder and activate the venv.
run python Brigid.py

Make the choices for input and output devices and the voice to use from the dropdowns and attempt to use this to ask some questions by typing to the prompt or toggling your voice input on with spacebar hold.  
I hope this brings some fun like other apps for animated LLM interaction.  You can change the persona to whatever you like and create your own 48 image poses using the templates provided as well there are 
2 conversion .py programs included to help if you copy them to your own persona sub folder and run them on your .png files then run the second .py to create the pose names from your converted files.

Enjoy asking Brigid questions and if you have AUTOMATIC1111 you only have to modify the start bat of that program to open up its port for external prompts.  << simple google search will tell you how.


    "Available Proxy Tools:\n"
    "- websurf: Retrieve web snippets and visual references for a topic.\n"
    "- web_search / web_search_exa: Look up live or current information when needed.\n"
    "- generate_image: Generate and save an image through the proxy and display it in the right tile."
The websurf tool does seem to be difficult in voice mode.  Try typing "websurf or WEBSURF a famous person name or subject topic"  Some images and a basic return should display in the right pane 
and the LLM response might vary since it is a function in the proxy while the LLM has no search capability.  

If you experience a file save location error, look in the AUTOMATIC1111 default save location.  <  I am working out the bug.  The proxy save location may need attention.
