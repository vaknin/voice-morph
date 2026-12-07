; Voice Morph installer (Inno Setup 6). Built by .github/workflows/windows.yml from dist\stage:
; voicemorph.exe, the engine's .py files and a bundled Python with its packages.
; Installs for all users, adds a Start menu entry, and installs the virtual microphone
; (VB-Audio Virtual Cable) and Microsoft's WebView2 runtime when they are missing.

#define AppVersion GetEnv("VM_VERSION")

[Setup]
AppId={{8C1E5B2A-6F0D-4C55-9C1B-3F7A2E5D9B41}
AppName=Voice Morph
AppVersion={#AppVersion}
AppPublisher=Voice Morph
AppPublisherURL=https://github.com/vaknin/voice-morph
DefaultDirName={autopf}\Voice Morph
DisableProgramGroupPage=yes
DisableDirPage=yes
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=VoiceMorph-Setup
SetupIconFile=voicemorph.ico
UninstallDisplayIcon={app}\voicemorph.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=force

[Tasks]
Name: "cable"; Description: "Install the virtual microphone (VB-Audio Virtual Cable, free; downloads 1 MB)"; Check: not CableInstalled
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "..\dist\stage\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
Source: "voicemorph.ico"; DestDir: "{app}"

[Icons]
Name: "{autoprograms}\Voice Morph"; Filename: "{app}\voicemorph.exe"; IconFilename: "{app}\voicemorph.ico"
Name: "{autodesktop}\Voice Morph"; Filename: "{app}\voicemorph.exe"; IconFilename: "{app}\voicemorph.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\voicemorph.exe"; Description: "Start Voice Morph"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\__pycache__"

[Code]
const
  CableUrl = 'https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack45.zip';
  WebView2Url = 'https://go.microsoft.com/fwlink/p/?LinkId=2124703';
  WebView2Key = 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';

var
  CableChecked, HasCable: Boolean;
  DownloadPage: TDownloadWizardPage;

function CableInstalled: Boolean;
var
  Code: Integer;
begin
  if not CableChecked then begin
    HasCable := Exec('powershell.exe',
      '-NoProfile -Command "if (Get-CimInstance Win32_SoundDevice | Where-Object { $_.Name -like ''*VB-Audio Virtual Cable*'' }) { exit 0 } else { exit 1 }"',
      '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0);
    CableChecked := True;
  end;
  Result := HasCable;
end;

function HasWebView2: Boolean;
var
  Version: String;
begin
  Result := (RegQueryStringValue(HKLM, WebView2Key, 'pv', Version) and (Version <> '') and (Version <> '0.0.0.0'))
    or (RegQueryStringValue(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Version)
        and (Version <> '') and (Version <> '0.0.0.0'));
end;

procedure InitializeWizard;
begin
  DownloadPage := CreateDownloadPage(SetupMessage(msgWizardPreparing), 'Downloading what Voice Morph needs...', nil);
end;

procedure RunOrFail(const FileName, Params, What: String);
var
  Code: Integer;
begin
  if not Exec(FileName, Params, '', SW_HIDE, ewWaitUntilTerminated, Code) then
    RaiseException('Could not run ' + What + '.');
  if Code <> 0 then
    Log(What + ' exited with code ' + IntToStr(Code));
end;

procedure InstallExtras;
var
  Python, Saved: String;
begin
  DownloadPage.Clear;
  if WizardIsTaskSelected('cable') then
    DownloadPage.Add(CableUrl, 'vbcable.zip', '');
  if not HasWebView2 then
    DownloadPage.Add(WebView2Url, 'MicrosoftEdgeWebview2Setup.exe', '');
  if not WizardIsTaskSelected('cable') and HasWebView2 then
    Exit;
  DownloadPage.Show;
  try
    DownloadPage.Download;
  finally
    DownloadPage.Hide;
  end;

  if not HasWebView2 then
    RunOrFail(ExpandConstant('{tmp}\MicrosoftEdgeWebview2Setup.exe'), '/silent /install', 'the WebView2 installer');

  if WizardIsTaskSelected('cable') then begin
    WizardForm.StatusLabel.Caption := 'Installing the virtual microphone...';
    Python := ExpandConstant('{app}\python\python.exe');
    Saved := ExpandConstant('{tmp}\defaults.json');
    // The cable makes itself the default playback and recording device: put the user's back.
    RunOrFail(Python, '"' + ExpandConstant('{app}\winaudio.py') + '" snapshot "' + Saved + '"', 'winaudio snapshot');
    RunOrFail(ExpandConstant('{sys}\tar.exe'), '-xf "' + ExpandConstant('{tmp}\vbcable.zip') + '" -C "' + ExpandConstant('{tmp}') + '"', 'tar');
    RunOrFail(ExpandConstant('{tmp}\VBCABLE_Setup_x64.exe'), '-i -h', 'the VB-Audio Virtual Cable installer');
    Sleep(3000);
    RunOrFail(Python, '"' + ExpandConstant('{app}\winaudio.py') + '" restore "' + Saved + '"', 'winaudio restore');
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
    InstallExtras;
end;
