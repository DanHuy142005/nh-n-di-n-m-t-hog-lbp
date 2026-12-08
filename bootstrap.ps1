# Keep this script ASCII for Windows PowerShell 5.1, including on Vietnamese paths.
$ErrorActionPreference = 'Stop'
$ProjectRoot = $PSScriptRoot

function Disable-ConsoleQuickEdit {
    # Selecting console text can suspend Python until Enter is pressed.
    try {
        if (-not ('FaceLauncher.ConsoleMode' -as [type])) {
            Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
namespace FaceLauncher {
    public static class ConsoleMode {
        [DllImport("kernel32.dll")] public static extern IntPtr GetStdHandle(int id);
        [DllImport("kernel32.dll")] public static extern bool GetConsoleMode(IntPtr h, out uint mode);
        [DllImport("kernel32.dll")] public static extern bool SetConsoleMode(IntPtr h, uint mode);
    }
}
'@
        }
        $handle = [FaceLauncher.ConsoleMode]::GetStdHandle(-10)
        [uint32]$mode = 0
        if ([FaceLauncher.ConsoleMode]::GetConsoleMode($handle, [ref]$mode)) {
            [void][FaceLauncher.ConsoleMode]::SetConsoleMode($handle, (($mode -bor 0x80) -band (-bnot 0x40)))
        }
    } catch {
        # Consoles without Win32 input handles can still run the application.
    }
}

function Test-PythonRuntime([string]$Executable) {
    if (-not $Executable -or -not (Test-Path -LiteralPath $Executable -PathType Leaf)) { return $false }
    try {
        & $Executable -I -c "import sys,struct,tkinter; assert sys.implementation.name == 'cpython' and sys.version_info[:2] == (3,12) and struct.calcsize('P') == 8; tkinter.Tcl()" *> $null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

function Find-PythonRuntime {
    $candidates = @()
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        try {
            $found = & $launcher.Source -3.12 -I -X utf8 -c 'import sys; print(sys.executable)' 2>$null
            if ($LASTEXITCODE -eq 0) { $candidates += $found }
        } catch { }
    }
    $candidates += Join-Path $env:LOCALAPPDATA 'FaceDetection\Python312\python.exe'
    $candidates += Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    $candidates += Join-Path $env:ProgramFiles 'Python312\python.exe'
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($pythonCommand -and $pythonCommand.Source -notlike '*\WindowsApps\*') {
        try {
            $found = & $pythonCommand.Source -I -X utf8 -c 'import sys; print(sys.executable)' 2>$null
            if ($LASTEXITCODE -eq 0) { $candidates += $found }
        } catch { }
    }
    foreach ($candidate in ($candidates | Select-Object -Unique)) {
        if (Test-PythonRuntime $candidate) { return $candidate }
    }
    return $null
}

function Install-PythonRuntime {
    if (-not [Environment]::Is64BitOperatingSystem) {
        throw 'This project requires 64-bit Windows and Python 3.12 (64-bit).'
    }
    $runtimeDirectory = Join-Path $env:LOCALAPPDATA 'FaceDetection\Python312'
    $downloadDirectory = Join-Path $env:TEMP ('face-python-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $downloadDirectory | Out-Null
    $installer = Join-Path $downloadDirectory 'python-3.12.10-amd64.exe'
    Write-Host '[Setup] Downloading Python 3.12.10 x64 from python.org...'
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing -TimeoutSec 180 -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile $installer
    $signature = Get-AuthenticodeSignature -LiteralPath $installer
    if ($signature.Status -ne 'Valid' -or $signature.SignerCertificate.Subject -notmatch 'O=Python Software Foundation(?:,|$)') {
        throw "Python installer signature verification failed. Installer kept at: $installer"
    }
    Write-Host '[Setup] Installing Python for the current Windows user (no Enter required)...'
    $installArguments = @('/quiet', 'InstallAllUsers=0', 'Include_launcher=0',
        'Include_pip=1', 'Include_tcltk=1', 'Include_test=0', 'Include_doc=0',
        'PrependPath=0', 'AssociateFiles=0', 'Shortcuts=0', '/norestart',
        ('TargetDir="' + $runtimeDirectory + '"'), '/log', ('"' + (Join-Path $downloadDirectory 'install.log') + '"'))
    $process = Start-Process -FilePath $installer -ArgumentList $installArguments -WindowStyle Hidden -Wait -PassThru
    if ($process.ExitCode -notin @(0, 3010)) {
        throw "Python installation failed ($($process.ExitCode)). Details: $downloadDirectory"
    }
    $executable = Join-Path $runtimeDirectory 'python.exe'
    if (-not (Test-PythonRuntime $executable)) { throw "Python runtime check failed: $executable" }
    return $executable
}

function Initialize-ProjectEnvironment {
    $environmentPath = Join-Path $ProjectRoot '.venv'
    $executable = Join-Path $environmentPath 'Scripts\python.exe'
    if (Test-PythonRuntime $executable) { return $executable }
    $basePython = Find-PythonRuntime
    if (-not $basePython) { $basePython = Install-PythonRuntime }
    if (Test-Path -LiteralPath $environmentPath) {
        # A copied .venv may point at Python on the previous machine. Preserve it.
        $resolvedRoot = (Resolve-Path -LiteralPath $ProjectRoot).Path.TrimEnd('\')
        $resolvedEnvironment = (Resolve-Path -LiteralPath $environmentPath).Path
        $backup = Join-Path $resolvedRoot ('.venv.backup.' + (Get-Date -Format 'yyyyMMddHHmmssfff'))
        if ($resolvedEnvironment -ne (Join-Path $resolvedRoot '.venv') -or
            -not $backup.StartsWith($resolvedRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Refusing to move an environment outside the project directory.'
        }
        Write-Host '[Setup] Preserving the old environment and creating a local one...'
        Move-Item -LiteralPath $resolvedEnvironment -Destination $backup
    }
    Write-Host '[Setup] Creating .venv...'
    & $basePython -I -m venv $environmentPath | Out-Host
    if ($LASTEXITCODE -ne 0 -or -not (Test-PythonRuntime $executable)) {
        throw 'Could not create .venv. Copy the project to a writable folder and try again.'
    }
    return $executable
}

function Test-ProjectDependencies([string]$Executable) {
    $probe = @'
import cv2, numpy, dlib, tkinter, scenedetect, joblib
from importlib.metadata import version
from skimage.feature import hog, local_binary_pattern
from sklearn.neighbors import KNeighborsClassifier
assert version('opencv-python') == '4.12.0.88'
assert version('numpy') == '2.2.6'
assert version('dlib-bin') == '20.0.1.post1'
assert version('scenedetect') == '0.6.7.1'
assert version('scikit-learn') == '1.6.1'
assert version('scikit-image') == '0.25.2'
assert version('joblib') == '1.6.0'
dlib.get_frontal_face_detector()
tkinter.Tcl()
'@
    try {
        & $Executable -I -c $probe *> $null
        return ($LASTEXITCODE -eq 0)
    } catch { return $false }
}

function Start-FaceDetection([string[]]$AppArguments) {
    $transcribing = $false
    try {
        Disable-ConsoleQuickEdit
        Set-Location -LiteralPath $ProjectRoot
        $env:PYTHONUTF8 = '1'
        $env:PYTHONIOENCODING = 'utf-8'
        [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
        $OutputEncoding = [Console]::OutputEncoding
        $env:PIP_NO_INPUT = '1'
        $env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
        $logs = Join-Path $ProjectRoot '.logs'
        New-Item -ItemType Directory -Path $logs -Force | Out-Null
        Start-Transcript -LiteralPath (Join-Path $logs 'setup.log') -Force | Out-Null
        $transcribing = $true
        foreach ($required in @('main.py', 'requirements.txt', 'HOG\detector.py',
            'models\lbpcascade_frontalface.xml', 'LBP mat ngang\lbpcascade_profileface.xml',
            'haarcascade_eye_tree_eyeglasses.xml')) {
            if (-not (Test-Path -LiteralPath (Join-Path $ProjectRoot $required) -PathType Leaf)) {
                throw "Missing project file: $required. Copy the entire project folder."
            }
        }
        Write-Host '[1/3] Checking Python 3.12 x64...'
        $python = Initialize-ProjectEnvironment
        Write-Host '[2/3] Checking detection and KNN libraries...'
        if (-not (Test-ProjectDependencies $python)) {
            Write-Host '[Setup] Installing required wheels. First setup needs Internet access...'
            & $python -m ensurepip --upgrade | Out-Host
            if ($LASTEXITCODE -ne 0) { throw 'Could not initialize pip.' }
            $pipArguments = @('-m', 'pip', 'install', '--no-input', '--disable-pip-version-check', '--only-binary=:all:')
            if (Test-Path -LiteralPath (Join-Path $ProjectRoot 'wheels') -PathType Container) {
                $pipArguments += @('--find-links', (Join-Path $ProjectRoot 'wheels'))
            }
            & $python @pipArguments -r (Join-Path $ProjectRoot 'requirements.txt') | Out-Host
            if ($LASTEXITCODE -ne 0 -or -not (Test-ProjectDependencies $python)) {
                throw 'Dependency setup failed. Check Internet access and .logs\setup.log, then run run.bat again.'
            }
        }
        Write-Host '[3/3] Starting face detection...'
        Stop-Transcript | Out-Null
        $transcribing = $false
        & $python (Join-Path $ProjectRoot 'main.py') @AppArguments | Out-Host
        return $LASTEXITCODE
    } catch {
        Write-Host ('[ERROR] ' + $_.Exception.Message) -ForegroundColor Red
        Write-Host 'See .logs\setup.log. Run run.bat from PowerShell to keep errors visible.'
        return 1
    } finally {
        if ($transcribing) { Stop-Transcript | Out-Null }
    }
}

if ($MyInvocation.InvocationName -ne '.') {
    exit (Start-FaceDetection -AppArguments $args)
}
