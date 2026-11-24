import json
import os
import shutil
import subprocess
from pathlib import Path
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'copy_models_to_jetson.ps1'


def run_script(source, *, ssh_exit=0, destination='models/final'):
    assert SCRIPT.is_file(), f'Transfer script is missing: {SCRIPT}'
    # Replace only the external network boundary; the real PowerShell script runs.
    code = f'''
$ErrorActionPreference = 'Stop'
function ssh {{ $global:SSHArgs = @($args); $global:LASTEXITCODE = {ssh_exit} }}
function scp {{ $global:SCPArgs = @($args); $global:LASTEXITCODE = 0 }}
try {{
    & '{SCRIPT}' -User nano -SourceDir '{source}' -RemoteDir '{destination}'
    @{{ssh=$global:SSHArgs; scp=$global:SCPArgs}} | ConvertTo-Json -Compress
}} catch {{
    Write-Output "FAILED: $($_.Exception.Message)"
    if ($global:SCPArgs) {{ Write-Output 'UNEXPECTED_SCP' }}
    exit 1
}}
'''
    return subprocess.run(['pwsh', '-NoProfile', '-Command', code], capture_output=True, text=True)


def test_copies_contents_to_new_jetson_directory(tmp_path):
    (tmp_path / 'yolov8n').mkdir()
    (tmp_path / 'yolov8n' / 'model.onnx').write_bytes(b'model')
    (tmp_path / 'README.md').write_text('info', encoding='utf-8')
    result = run_script(tmp_path)
    assert result.returncode == 0, result.stderr + result.stdout
    payload = json.loads(result.stdout.splitlines()[-1])
    assert payload['ssh'][0] == 'nano@192.168.0.183'
    assert 'mkdir -p' in payload['ssh'][1]
    assert 'ls -A' in payload['ssh'][1]
    assert payload['scp'][0] == '-r'
    assert set(payload['scp'][1:-1]) == {str(tmp_path / 'README.md'), str(tmp_path / 'yolov8n')}
    assert payload['scp'][-1] == 'nano@192.168.0.183:models/final/'


def test_refuses_transfer_when_remote_directory_check_fails(tmp_path):
    (tmp_path / 'model.onnx').write_bytes(b'model')
    result = run_script(tmp_path, ssh_exit=3)
    assert result.returncode != 0
    assert 'UNEXPECTED_SCP' not in result.stdout


def test_rejects_unsafe_remote_path_before_network_use(tmp_path):
    (tmp_path / 'model.onnx').write_bytes(b'model')
    result = run_script(tmp_path, destination='models/../other')
    assert result.returncode != 0
    assert 'UNEXPECTED_SCP' not in result.stdout


@pytest.mark.parametrize('shell', ['powershell.exe', 'pwsh'])
def test_file_invocation_resolves_default_source_before_validation(shell):
    # Invalid destination stops execution before SSH, while still exercising
    # the default source parameter with the same -File entry point as users.
    result = subprocess.run(
        [shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(SCRIPT),
         '-User', 'nano', '-RemoteDir', 'models/../invalid'],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert 'RemoteDir must be' in result.stderr
    assert 'Cannot bind argument' not in result.stderr


@pytest.mark.parametrize('shell', ['powershell.exe', 'pwsh'])
def test_default_source_is_relative_to_script_location(tmp_path, shell):
    script = tmp_path / 'deploy' / 'jetson' / 'copy_models_to_jetson.ps1'
    script.parent.mkdir(parents=True)
    shutil.copy2(SCRIPT, script)
    source = tmp_path / 'models' / 'final' / 'clean_split_20261117'
    source.mkdir(parents=True)
    expected = source / 'example.onnx'
    expected.write_bytes(b'model')
    code = f'''
function ssh {{ $global:LASTEXITCODE = 0 }}
function scp {{ $global:SCPArgs = @($args); $global:LASTEXITCODE = 0 }}
& '{script}' -User nano
@($global:SCPArgs) | ConvertTo-Json -Compress
'''
    result = subprocess.run([shell, '-NoProfile', '-Command', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    arguments = json.loads(result.stdout.splitlines()[-1])
    assert str(expected) in arguments
    assert arguments[-1] == 'nano@192.168.0.183:Projects/optimising-infrared-object-detection/models/final/clean_split_20261117/'


@pytest.mark.skipif(not Path('C:/Program Files/Git/bin/bash.exe').exists(), reason='Git Bash is unavailable')
def test_real_remote_shell_refuses_nonempty_directory(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'model.onnx').write_bytes(b'model')
    destination = tmp_path / 'remote' / 'Projects' / 'optimising-infrared-object-detection' / 'models' / 'final' / 'clean_split_20261117'
    destination.mkdir(parents=True)
    existing = destination / 'existing.txt'
    existing.write_text('keep', encoding='utf-8')
    code = f'''
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath '{tmp_path / 'remote'}'
function ssh {{ & 'C:/Program Files/Git/bin/bash.exe' -c $args[1]; $global:LASTEXITCODE = $LASTEXITCODE }}
function scp {{ Write-Output 'UNEXPECTED_SCP'; $global:LASTEXITCODE = 0 }}
try {{ & '{SCRIPT}' -User nano -SourceDir '{source}' }} catch {{ exit 7 }}
'''
    result = subprocess.run(['pwsh', '-NoProfile', '-Command', code], capture_output=True, text=True)
    assert result.returncode == 7, result.stdout + result.stderr
    assert 'Destination is not empty' in result.stderr
    assert 'UNEXPECTED_SCP' not in result.stdout
    assert existing.read_text(encoding='utf-8') == 'keep'


@pytest.mark.skipif(not Path('C:/Program Files/Git/bin/bash.exe').exists(), reason='Git Bash is unavailable')
def test_real_remote_shell_creates_missing_directory(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'model.onnx').write_bytes(b'model')
    remote = tmp_path / 'remote'
    remote.mkdir()
    code = f'''
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath '{remote}'
function ssh {{ & 'C:/Program Files/Git/bin/bash.exe' -c $args[1]; $global:LASTEXITCODE = $LASTEXITCODE }}
function scp {{ $global:LASTEXITCODE = 0 }}
& '{SCRIPT}' -User nano -SourceDir '{source}'
'''
    result = subprocess.run(['pwsh', '-NoProfile', '-Command', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (remote / 'Projects' / 'optimising-infrared-object-detection' / 'models' / 'final' / 'clean_split_20261117').is_dir()


@pytest.mark.skipif(not Path('C:/Windows/Microsoft.NET/Framework64/v4.0.30319/csc.exe').exists()
                    or not Path('C:/Program Files/Git/bin/bash.exe').exists(), reason='Native test tools unavailable')
def test_windows_powershell_native_ssh_argument_checks_empty_and_nonempty_directories(tmp_path):
    # Capture actual Windows native-process arguments rather than replacing SSH
    # with a PowerShell function, which bypasses the Windows quoting boundary.
    tools = tmp_path / 'bin'
    tools.mkdir()
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'model.onnx').write_bytes(b'model')
    cs = tmp_path / 'capture.cs'
    cs.write_text('''using System; using System.IO; class Program {
        static void Main(string[] args) {
            if (Path.GetFileName(Environment.GetCommandLineArgs()[0]).ToLowerInvariant() == "ssh.exe")
                File.WriteAllLines(Environment.GetEnvironmentVariable("SSH_ARGS_PATH"), args);
        }
    }''', encoding='utf-8')
    ssh = tools / 'ssh.exe'
    subprocess.run(['C:/Windows/Microsoft.NET/Framework64/v4.0.30319/csc.exe', '/nologo', f'/out:{ssh}', str(cs)],
                   check=True, capture_output=True, text=True)
    shutil.copy2(ssh, tools / 'scp.exe')
    capture = tmp_path / 'ssh_args.txt'
    env = {**os.environ, 'PATH': str(tools) + os.pathsep + os.environ['PATH'], 'SSH_ARGS_PATH': str(capture)}
    result = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(SCRIPT),
                             '-User', 'nano', '-SourceDir', str(source)], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    arguments = capture.read_text(encoding='utf-8-sig').splitlines()
    assert arguments[0].startswith('nano@')
    remote_command = ' '.join(arguments[1:])  # OpenSSH joins command arguments before remote execution.
    remote = tmp_path / 'remote'
    remote.mkdir()
    empty = subprocess.run(['C:/Program Files/Git/bin/bash.exe', '-c', remote_command], cwd=remote,
                           capture_output=True, text=True)
    assert empty.returncode == 0, f'Empty destination rejected: {empty.stderr}; command={remote_command}'
    existing = remote / 'Projects' / 'optimising-infrared-object-detection' / 'models' / 'final' / 'clean_split_20261117' / '.existing file.txt'
    existing.write_text('keep', encoding='utf-8')
    (existing.parent / 'second file.txt').write_text('also keep', encoding='utf-8')
    occupied = subprocess.run(['C:/Program Files/Git/bin/bash.exe', '-c', remote_command], cwd=remote,
                              capture_output=True, text=True)
    assert occupied.returncode == 3, occupied.stderr
    assert existing.read_text(encoding='utf-8') == 'keep'
