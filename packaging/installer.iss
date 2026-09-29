; Inno Setup script for the Microscopy-Focus-QC Windows installer.
; Built by packaging/build.ps1:  ISCC /DAppVersion=<ver> /DSourceDir=<dist\Microscopy-Focus-QC> /DOutputDir=<out>

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #error SourceDir must point to the PyInstaller output folder
#endif
#ifndef OutputDir
  #define OutputDir "."
#endif

[Setup]
AppId={{6C1B7E0A-3F52-4C8E-9C1D-2B7F4E8A9D13}
AppName=Microscopy-Focus-QC
AppVersion={#AppVersion}
AppVerName=Microscopy-Focus-QC {#AppVersion}
AppPublisher=Microscopy-Focus-QC
AppPublisherURL=https://github.com/saeedrafieyan/Microscopy-Focus-QC
DefaultDirName={autopf}\Microscopy-Focus-QC
DefaultGroupName=Microscopy-Focus-QC
DisableProgramGroupPage=yes
; Per-user install by default (no administrator rights needed); users may choose all users.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=Microscopy-Focus-QC-{#AppVersion}-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\Microscopy-Focus-QC.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Microscopy-Focus-QC"; Filename: "{app}\Microscopy-Focus-QC.exe"
Name: "{group}\Uninstall Microscopy-Focus-QC"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Microscopy-Focus-QC"; Filename: "{app}\Microscopy-Focus-QC.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Microscopy-Focus-QC.exe"; Description: "{cm:LaunchProgram,Microscopy-Focus-QC}"; Flags: nowait postinstall skipifsilent
