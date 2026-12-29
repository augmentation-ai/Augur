#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
'use strict';
const {spawnSync} = require('node:child_process');
const path = require('node:path');
const python = process.platform === 'win32' ? 'python' : 'python3';
const args = ['-IB', path.join(__dirname, 'cli.py'), ...process.argv.slice(2)];
const child = spawnSync(python, args, {stdio: 'inherit', shell: false});
if (child.error) {
  console.error('augur-ai requires Python 3.9+ on PATH:', child.error.message);
}
process.exitCode = child.status ?? 1;
