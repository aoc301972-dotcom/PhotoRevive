; Inno Setup script — builds PhotoRevive_Setup.exe from dist\PhotoRevive
[Setup]
AppName=PhotoRevive
AppVersion=1.0
AppPublisher=PhotoRevive
DefaultDirName={autopf}\PhotoRevive
DefaultGroupName=PhotoRevive
OutputDir=installer_output
OutputBaseFilename=PhotoRevive_Setup
SetupIconFile=app\icon.ico
UninstallDisplayIcon={app}\PhotoRevive.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "contextmenu"; Description: "Add ""Open with PhotoRevive"" to the right-click menu of images"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "dist\PhotoRevive\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\PhotoRevive"; Filename: "{app}\PhotoRevive.exe"
Name: "{group}\Uninstall PhotoRevive"; Filename: "{uninstallexe}"
Name: "{autodesktop}\PhotoRevive"; Filename: "{app}\PhotoRevive.exe"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\image\shell\PhotoRevive"; ValueType: string; ValueName: ""; ValueData: "Open with PhotoRevive"; Flags: uninsdeletekey; Tasks: contextmenu
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\image\shell\PhotoRevive"; ValueType: string; ValueName: "Icon"; ValueData: """{app}\PhotoRevive.exe"""; Tasks: contextmenu
Root: HKCU; Subkey: "Software\Classes\SystemFileAssociations\image\shell\PhotoRevive\command"; ValueType: string; ValueName: ""; ValueData: """{app}\PhotoRevive.exe"" ""%1"""; Tasks: contextmenu

[Run]
Filename: "{app}\PhotoRevive.exe"; Description: "{cm:LaunchProgram,PhotoRevive}"; Flags: nowait postinstall skipifsilent
