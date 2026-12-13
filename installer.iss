; Inno Setup script: one PhotoSearch-Setup.exe around the PyInstaller folder.
; Build dist\PhotoSearch first, then: iscc /DAppVersion=0.1.0 installer.iss
; Installs for the current user only, so no administrator rights are needed.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId=PhotoSearch.Desktop
AppName=PhotoSearch
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\PhotoSearch
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=assets\icon.ico
UninstallDisplayIcon={app}\PhotoSearch.exe
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
OutputDir=installer-output
OutputBaseFilename=PhotoSearch-Setup

[Languages]
Name: "czech"; MessagesFile: "compiler:Languages\Czech.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"

[Files]
Source: "dist\PhotoSearch\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\PhotoSearch"; Filename: "{app}\PhotoSearch.exe"
Name: "{autodesktop}\PhotoSearch"; Filename: "{app}\PhotoSearch.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\PhotoSearch.exe"; Description: "{cm:LaunchProgram,PhotoSearch}"; Flags: nowait postinstall skipifsilent
; The application's own updater passes /UPDATE: start it again afterwards.
Filename: "{app}\PhotoSearch.exe"; Flags: nowait; Check: IsUpdate

[Code]
function IsUpdate: Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 1 to ParamCount do
    if CompareText(ParamStr(I), '/UPDATE') = 0 then
      Result := True;
end;
