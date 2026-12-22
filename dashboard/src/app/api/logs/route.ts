import { NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';
import os from 'os';
import { guardResponse } from '@/lib/guardResponse';

export async function GET(req: Request) {
  const blocked = guardResponse(req);
  if (blocked) return blocked;

  try {
    const logPath = path.join(os.homedir(), '.memoire', 'logs', 'mcp-server.jsonl');

    if (!fs.existsSync(logPath)) {
      return NextResponse.json({ logs: [] });
    }

    const MAX_TAIL_BYTES = 2 * 1024 * 1024;
    const stat = fs.statSync(logPath);
    const start = Math.max(0, stat.size - MAX_TAIL_BYTES);
    const length = stat.size - start;
    if (length <= 0) {
      return NextResponse.json({ logs: [] });
    }
    const fd = fs.openSync(logPath, 'r');
    let content = '';
    try {
      const buf = Buffer.alloc(length);
      const bytesRead = fs.readSync(fd, buf, 0, length, start);
      content = buf.subarray(0, bytesRead).toString('utf8');
    } finally {
      fs.closeSync(fd);
    }
    const lines = content.split('\n');
    // Drop the possibly truncated first line when reading from an offset.
    if (start > 0 && lines.length > 0) {
      lines.shift();
    }
    const logs = [];

    // Parse lines from last to first
    for (let i = lines.length - 1; i >= 0; i--) {
      const line = lines[i].trim();
      if (line) {
        try {
          logs.push(JSON.parse(line));
        } catch {
          // Ignore invalid JSON lines
        }
      }
      if (logs.length >= 500) {
        break;
      }
    }

    return NextResponse.json({ logs });
  } catch (error: any) {
    return NextResponse.json({ error: error.message }, { status: 500 });
  }
}
