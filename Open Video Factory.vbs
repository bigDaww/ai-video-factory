Option Explicit

Dim fs, shell, root, app, python
Set fs = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
root = fs.GetParentFolderName(WScript.ScriptFullName)
app = fs.BuildPath(root, "video-factory-app")
python = fs.BuildPath(app, ".venv\Scripts\pythonw.exe")
If Not fs.FileExists(python) Then
    python = fs.BuildPath(root, "voiceover-factory\.venv\Scripts\pythonw.exe")
End If
If Not fs.FileExists(python) Then
    MsgBox "Run setup_windows.bat once to install the local environment.", vbExclamation, "Video Factory"
    WScript.Quit 1
End If
shell.CurrentDirectory = app
shell.Run """" & python & """ -B -m factory.desktop", 0, False
