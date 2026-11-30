#!/usr/bin/env node
"use strict";

const { cliRun } = require("../index.js");

const code = cliRun(process.argv.slice(2));
process.exit(code);
