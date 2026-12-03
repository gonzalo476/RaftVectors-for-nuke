; RaftVectors - Windows installer (Inno Setup 6)
;
; Installs the plugin the same way KeenTools does, with nothing to configure in
; .nuke: into Nuke's third-party plugin folder for this Nuke version,
;
;     C:\Program Files\Common Files\Nuke\<NukeVersion>\plugins\RaftVectors
;
; At startup, Nuke's own plugins\init.py walks nuke.pluginInstallLocation()
; (that folder) recursively and adds every subfolder to the plugin path, so
; RaftVectors.dll and menu.py are found automatically for every user of the
; machine.
;
; Built by tools\make_release.ps1, which passes:
;   /DAppVersion=1.0.0  /DNukeVersion=17.1  /DAppGuid=<installerAppId of nuke_versions.json, no braces>  /DCudaVersion=12
;   /DStageDir=<staged release>  /DOutputDir=<dist>
; /DTestBuild=<folder> makes a per-user test installer that installs into <folder>
; and skips the running-Nuke check on uninstall (never ship it).

#ifndef AppVersion
  #error AppVersion is not defined (build it with tools\make_release.ps1)
#endif
#ifndef NukeVersion
  #error NukeVersion is not defined
#endif
#ifndef AppGuid
  #error AppGuid is not defined (installerAppId in nuke_versions.json)
#endif
#ifndef StageDir
  #error StageDir is not defined
#endif
#ifndef CudaVersion
  #error CudaVersion is not defined (cuda in nuke_versions.json)
#endif
#ifndef OutputDir
  #define OutputDir "."
#endif

[Setup]
; One AppId per Nuke version (nuke_versions.json), so the installers for different
; Nuke versions live side by side. Never change a released one: Windows uses it
; to find a previous install to upgrade.
AppId={{{#AppGuid}
AppName=RaftVectors for Nuke {#NukeVersion}
AppVersion={#AppVersion}
AppVerName=RaftVectors {#AppVersion} for Nuke {#NukeVersion}
AppPublisher=RaftVectors contributors
VersionInfoVersion={#AppVersion}
VersionInfoDescription=RaftVectors installer
#ifdef TestBuild
; Test-only build (tools\test_installer.py): per-user, no admin, into a scratch folder.
DefaultDirName={#TestBuild}
PrivilegesRequired=lowest
#else
DefaultDirName={commoncf64}\Nuke\{#NukeVersion}\plugins\RaftVectors
PrivilegesRequired=admin
#endif
DisableDirPage=yes
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile={#StageDir}\LICENSE.txt
OutputDir={#OutputDir}
#ifdef TestBuild
OutputBaseFilename=RaftVectors-test-setup
#else
OutputBaseFilename=RaftVectors-{#AppVersion}-nuke{#NukeVersion}-win64-setup
#endif
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayName=RaftVectors {#AppVersion} (Nuke {#NukeVersion})
; Nuke is never closed by the installer: a loaded DLL is renamed instead (see PrepareToInstall).
CloseApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"

[CustomMessages]
english.NukeNotFound=Nuke {#NukeVersion} was not found in C:\Program Files.%n%nThis build of RaftVectors only works in Nuke {#NukeVersion}. Install anyway?
spanish.NukeNotFound=No se encontró Nuke {#NukeVersion} en C:\Program Files.%n%nEsta versión de RaftVectors solo funciona en Nuke {#NukeVersion}. ¿Instalar de todos modos?
english.NoNvidia=No NVIDIA driver was found (nvcuda.dll).%n%nRaftVectors needs an NVIDIA GPU with a recent driver (CUDA {#CudaVersion} or newer). Install anyway?
spanish.NoNvidia=No se encontró el driver de NVIDIA (nvcuda.dll).%n%nRaftVectors necesita una GPU NVIDIA con un driver reciente (CUDA {#CudaVersion} o superior). ¿Instalar de todos modos?
english.RemoveLegacy=Remove the previous RaftVectors install from %1 (and its line in init.py)
spanish.RemoveLegacy=Quitar la instalación anterior de RaftVectors de %1 (y su línea en init.py)
english.LegacyGroup=Previous installation:
spanish.LegacyGroup=Instalación anterior:
english.RestartNuke=Nuke is running. Restart Nuke to load this version of RaftVectors.
spanish.RestartNuke=Nuke está abierto. Reinícialo para cargar esta versión de RaftVectors.
english.CloseNukeToUninstall=Please close Nuke before uninstalling RaftVectors.%n%nClick Retry when Nuke is closed.
spanish.CloseNukeToUninstall=Cierra Nuke antes de desinstalar RaftVectors.%n%nPulsa Reintentar cuando Nuke esté cerrado.

[Tasks]
Name: "removelegacy"; Description: "{cm:RemoveLegacy,{code:LegacyDir}}"; GroupDescription: "{cm:LegacyGroup}"; Check: LegacyInstallExists

[Files]
Source: "{#StageDir}\RaftVectors\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\README.txt"; DestDir: "{app}"; Flags: ignoreversion isreadme; Languages: english
Source: "{#StageDir}\LEEME.txt"; DestDir: "{app}"; Flags: ignoreversion isreadme; Languages: spanish
Source: "{#StageDir}\README.txt"; DestDir: "{app}"; Flags: ignoreversion; Languages: spanish
Source: "{#StageDir}\LEEME.txt"; DestDir: "{app}"; Flags: ignoreversion; Languages: english
Source: "{#StageDir}\LICENSE.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\LICENSE_RAFT.txt"; DestDir: "{app}"; Flags: ignoreversion

[UninstallDelete]
; DLLs renamed aside while Nuke was running (RaftVectors.dll.old-*).
Type: files; Name: "{app}\*.old-*"
Type: dirifempty; Name: "{app}"

[Code]
const
  PluginLine = 'nuke.pluginAddPath("./RaftVectors")';

var
  NukeWasRunning: Boolean;

{ ---- Helpers ----------------------------------------------------------------- }

function IsNukeRunning(): Boolean;
var
  Locator, Service, Processes: Variant;
begin
  Result := False;
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Service := Locator.ConnectServer('.', 'root\CIMV2');
    Processes := Service.ExecQuery('SELECT ProcessId FROM Win32_Process WHERE Name LIKE ''Nuke%.exe''');
    Result := Processes.Count > 0;
  except
    Result := False;
  end;
end;

function NukeIsInstalled(): Boolean;
var
  Search: TFindRec;
begin
  Result := FindFirst(ExpandConstant('{commonpf64}\Nuke{#NukeVersion}v*'), Search);
  if Result then
    FindClose(Search);
end;

{ The per-user .nuke folder Nuke reads: %HOME%\.nuke if HOME is set, else %USERPROFILE%\.nuke. }
function UserNukeDir(): String;
begin
  Result := GetEnv('HOME');
  if Result = '' then
    Result := GetEnv('USERPROFILE');
  Result := AddBackslash(Result) + '.nuke';
end;

{ Older releases installed into .nuke\RaftVectors and added a line to init.py. }
function LegacyDir(Param: String): String;
begin
  Result := UserNukeDir() + '\RaftVectors';
end;

function LegacyInstallExists(): Boolean;
begin
  Result := FileExists(LegacyDir('') + '\RaftVectors.dll');
end;

{ Removes exactly our line from init.py, keeping every other byte of the file. }
procedure RemovePluginLineFromInitPy();
var
  InitPy: String;
  Content: AnsiString;
  Text: String;
begin
  InitPy := UserNukeDir() + '\init.py';
  if not LoadStringFromFile(InitPy, Content) then
    exit;
  Text := Content;
  StringChangeEx(Text, PluginLine + #13#10, '', True);
  StringChangeEx(Text, PluginLine + #10, '', True);
  StringChangeEx(Text, PluginLine, '', True);
  if Text <> String(Content) then
    SaveStringToFile(InitPy, AnsiString(Text), False);
end;

procedure RemoveLegacyInstall();
var
  Dll: String;
begin
  Dll := LegacyDir('') + '\RaftVectors.dll';
  { A DLL loaded by a running Nuke cannot be deleted, but it can be renamed. }
  if FileExists(Dll) and not DeleteFile(Dll) then
    RenameFile(Dll, Dll + '.old-' + GetDateTimeString('yyyymmddhhnnss', #0, #0));
  DelTree(LegacyDir(''), True, True, True);
  RemovePluginLineFromInitPy();
end;

{ ---- Install ----------------------------------------------------------------- }

function InitializeSetup(): Boolean;
begin
  Result := True;
  if not NukeIsInstalled() then
    Result := SuppressibleMsgBox(CustomMessage('NukeNotFound'), mbConfirmation, MB_YESNO, IDYES) = IDYES;
  if Result and not FileExists(ExpandConstant('{sys}\nvcuda.dll')) then
    Result := SuppressibleMsgBox(CustomMessage('NoNvidia'), mbConfirmation, MB_YESNO, IDYES) = IDYES;
end;

{ Upgrading while Nuke is open: Windows lets us rename the loaded DLL, so the
  running Nuke keeps using the old copy and the next start loads the new one. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Dll: String;
  Search: TFindRec;
begin
  Result := '';
  NukeWasRunning := IsNukeRunning();
  if FindFirst(ExpandConstant('{app}\*.old-*'), Search) then
  begin
    try
      repeat
        DeleteFile(ExpandConstant('{app}\') + Search.Name);
      until not FindNext(Search);
    finally
      FindClose(Search);
    end;
  end;
  Dll := ExpandConstant('{app}\RaftVectors.dll');
  if FileExists(Dll) and not DeleteFile(Dll) then
    RenameFile(Dll, Dll + '.old-' + GetDateTimeString('yyyymmddhhnnss', #0, #0));
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('removelegacy') then
    RemoveLegacyInstall();
  if (CurStep = ssDone) and NukeWasRunning and not WizardSilent() then
    MsgBox(CustomMessage('RestartNuke'), mbInformation, MB_OK);
end;

{ ---- Uninstall --------------------------------------------------------------- }

function InitializeUninstall(): Boolean;
begin
  Result := True;
#ifndef TestBuild
  while Result and IsNukeRunning() do
    Result := SuppressibleMsgBox(CustomMessage('CloseNukeToUninstall'), mbError, MB_RETRYCANCEL, IDCANCEL) = IDRETRY;
#endif
end;
