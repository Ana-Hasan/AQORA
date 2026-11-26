import { execFileSync } from 'node:child_process';
import process from 'node:process';

const ports = [5173, 3001, 8000];

function getWindowsPids(port) {
  const output = execFileSync('netstat', ['-ano', '-p', 'tcp'], { encoding: 'utf8' });
  const pids = output.split(/\r?\n/).flatMap((line) => {
    const fields = line.trim().split(/\s+/);
    if (fields[0]?.toUpperCase() !== 'TCP' || fields[3]?.toUpperCase() !== 'LISTENING') return [];
    const localPort = fields[1]?.match(/:(\d+)$/)?.[1];
    const pid = fields[4];
    return localPort === String(port) && /^\d+$/.test(pid || '') ? [pid] : [];
  });
  return [...new Set(pids)];
}

function getUnixPids(port) {
  try {
    const output = execFileSync('lsof', ['-ti', `tcp:${port}`], { encoding: 'utf8' });
    return [...new Set(output.trim().split(/\s+/).filter(Boolean))];
  } catch {
    return [];
  }
}

for (const port of ports) {
  const pids = process.platform === 'win32' ? getWindowsPids(port) : getUnixPids(port);
  for (const pid of pids) {
    if (Number(pid) === process.pid) continue;
    try {
      if (process.platform === 'win32') execFileSync('taskkill', ['/PID', pid, '/T', '/F'], { stdio: 'ignore' });
      else process.kill(Number(pid), 'SIGTERM');
      console.log(`Stopped PID ${pid} on dev port ${port}`);
    } catch (error) {
      if (error.code !== 'ESRCH') console.warn(`Could not stop PID ${pid} on port ${port}: ${error.message}`);
    }
  }
}
