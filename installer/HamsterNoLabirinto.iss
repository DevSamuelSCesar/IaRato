; Instalador do Hamster no Labirinto (Inno Setup 6).
; Gere com: powershell -File installer\build_installer.ps1
; (o script roda o PyInstaller, opcionalmente assina e chama o ISCC com este arquivo)

#define AppName "Hamster no Labirinto"
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#define AppExe "RatoNoLabirinto.exe"

[Setup]
AppId={{6F3B2A71-8C4D-4E59-9B1A-2D7E5C0F4A83}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppName}
DefaultDirName={autopf}\HamsterNoLabirinto
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; instala sem pedir administrador (na pasta do usuário); quem quiser pode escolher "para todos"
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist\instalador
OutputBaseFilename=HamsterNoLabirinto-Instalador-{#AppVersion}
SetupIconFile=..\ratmaze\assets\icon.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
WizardStyle=modern
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=4
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
VersionInfoDescription=Instalador do {#AppName}
#ifdef SIGN
; assinatura: o build_installer.ps1 passa /Ssigntool=... quando há certificado
SignTool=signtool
SignedUninstaller=yes
#endif

[Languages]
Name: "brazilianportuguese"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\RatoNoLabirinto\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\Desinstalar {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

; O cérebro do hamster (~\.ratmaze\brain.pt) NÃO é apagado ao desinstalar: reinstalar continua de onde parou.
