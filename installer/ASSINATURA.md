# Assinar o instalador (para o Windows não acusar o programa)

Sem assinatura, o Windows mostra **"O Windows protegeu o computador"** (SmartScreen) e "Editor desconhecido".
O usuário ainda consegue instalar em **Mais informações → Executar assim mesmo**, mas assusta.
Para sumir com o aviso, o instalador precisa ser assinado com um **certificado de assinatura de código**
emitido por uma empresa reconhecida pelo Windows. Um certificado criado no próprio PC não serve.

## Opções de certificado

| Opção | Custo aproximado | Observações |
| --- | --- | --- |
| **SignPath Foundation** (programa para código aberto) | Gratuito | Assina de graça projetos open source aprovados. O repositório precisa ser público, ter licença aberta e gerar o instalador por um build automatizado (ex.: GitHub Actions). A assinatura sai em nome da SignPath Foundation. Inscrição em <https://signpath.org>. |
| **Certum Open Source Code Signing** | Baixo (algumas dezenas de euros por ano) | Certificado em nome do desenvolvedor, voltado a quem publica código aberto; exige verificação de identidade e um leitor/cartão ou assinatura na nuvem do emissor. |
| **Azure Trusted Signing** (Microsoft, hoje chamado Artifact Signing) | ~US$ 10/mês | O mais barato e o mais rápido de ganhar a confiança do SmartScreen. Exige conta no Azure e verificação de identidade (pessoa física ou empresa, conforme o país atendido). Não há arquivo de certificado: a assinatura acontece na nuvem. |
| Certificado **OV** (DigiCert, Sectigo, SSL.com…) | ~US$ 200–400/ano | Vem num token USB ou na nuvem do emissor. O SmartScreen confia aos poucos, conforme o programa é baixado. |
| Certificado **EV** | ~US$ 300–600/ano | Igual ao OV, com validação mais rígida da empresa. |

Confira preços e requisitos atuais no site de cada emissor antes de contratar.

**Importante:** mesmo assinado, um programa novo pode mostrar o aviso do SmartScreen por um tempo, até
juntar "reputação" (downloads sem reclamação). A assinatura faz o aviso sumir mais cedo e mostra o nome do
editor em vez de "desconhecido".

## Como assinar depois de ter o certificado

**Certificado OV/EV instalado no Windows** (token USB ou `.pfx` importado; ao importar, quem digita a senha é você):

```powershell
Get-ChildItem Cert:\CurrentUser\My -CodeSigningCert | Select-Object Subject, Thumbprint
powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1 -CertThumbprint COLE_A_IMPRESSAO_DIGITAL
```

**Azure Trusted Signing:**

1. Instale o cliente: `winget install -e --id Microsoft.Azure.TrustedSigningClientTools`
2. Crie um `metadata.json` com o endpoint, a conta e o perfil de certificado do seu Azure.
3. Entre na conta: `az login`
4. Rode:

```powershell
powershell -ExecutionPolicy Bypass -File installer\build_installer.ps1 `
  -TrustedSigningMetadata C:\caminho\metadata.json `
  -TrustedSigningDlib "C:\caminho\Azure.CodeSigning.Dlib.dll"
```

O script assina o `RatoNoLabirinto.exe`, o instalador e o desinstalador, com carimbo de tempo, e confere tudo
com `signtool verify`.

## Outras medidas já aplicadas contra falso positivo de antivírus

- O PyInstaller gera **pasta** (não arquivo único), o formato que menos dispara antivírus.
- **Sem UPX**: executável comprimido é um gatilho clássico de falso positivo.
- O `.exe` tem **ícone e informações de versão** (produto, descrição, versão).
- Se algum antivírus ainda marcar o programa, envie o arquivo como falso positivo:
  Microsoft Defender em <https://www.microsoft.com/wdsi/filesubmission>.
