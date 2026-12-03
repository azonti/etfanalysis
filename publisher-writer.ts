import { configs, md5Hash } from './publisher-common.js';
import fs from 'node:fs/promises';
import { createWriteStream } from 'node:fs';

interface AnnualReturnPyOutput {
  leverage: number;
  supplementaryLeverage?: number;
  hasAbnormalDailyReturn?: boolean;
  lastDate: string;
  firstDate: string;
  lowerBoundOfAnnualVolatility: number;
  upperBoundOfAnnualVolatility: number;
  lowerBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility: number;
  upperBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility: number;
  sublowerBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility: number;
  subupperBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility: number;
}

function annualReturnPyStdoutParser(stdout: string): AnnualReturnPyOutput {
  const lines = stdout.trim().split('\n');
  const output: Partial<AnnualReturnPyOutput> = {};
  for (const line of lines) {
    switch (true) {
      case !line.trim():
        break;
      case line.startsWith('Leverage:'):
        output.leverage = parseFloat(line.replace('Leverage:', '').trim());
        break;
      case line.startsWith('Supplementary leverage:'):
        output.supplementaryLeverage = parseFloat(line.replace('Supplementary leverage:', '').trim());
        break;
      case line.startsWith('Abnormal daily return:'):
        output.hasAbnormalDailyReturn = true;
        break;
      case line.startsWith('Last date:'):
        output.lastDate = line.replace('Last date:', '').trim();
        break;
      case line.startsWith('First date:'):
        output.firstDate = line.replace('First date:', '').trim();
        break;
      case line.startsWith('90% confidence interval of annual volatility:'):
        {
          const match = /90% confidence interval of annual volatility: \[(.*), (.*)\]/.exec(line);
          if (!match?.[1] || !match[2]) {
            throw new Error(`Failed to parse confidence interval of annual volatility from line: ${line}`);
          }
          output.lowerBoundOfAnnualVolatility = parseFloat(match[1]);
          output.upperBoundOfAnnualVolatility = parseFloat(match[2]);
        }
        break;
      case line.startsWith('80% confidence interval of annual drift minus halved squared annual volatility:'):
        {
          const match = /80% confidence interval of annual drift minus halved squared annual volatility: \[(.*), (.*)\]/.exec(line);
          if (!match?.[1] || !match[2]) {
            throw new Error(`Failed to parse confidence interval of annual drift minus halved squared annual volatility from line: ${line}`);
          }
          output.lowerBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility = parseFloat(match[1]);
          output.upperBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility = parseFloat(match[2]);
        }
        break;
      case line.startsWith('50% confidence interval of annual drift minus halved squared annual volatility:'):
        {
          const match = /50% confidence interval of annual drift minus halved squared annual volatility: \[(.*), (.*)\]/.exec(line);
          if (!match?.[1] || !match[2]) {
            throw new Error(`Failed to parse confidence interval of annual drift minus halved squared annual volatility from line: ${line}`);
          }
          output.sublowerBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility = parseFloat(match[1]);
          output.subupperBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility = parseFloat(match[2]);
        }
        break;
      default:
        throw new Error(`Unexpected line in annual_return.py stdout: ${line}`);
    }
  }
  if (output.leverage === undefined) {
    throw new Error('Missing leverage in annual_return.py stdout');
  }
  if (output.lastDate === undefined) {
    throw new Error('Missing last date in annual_return.py stdout');
  }
  if (output.firstDate === undefined) {
    throw new Error('Missing first date in annual_return.py stdout');
  }
  if (output.lowerBoundOfAnnualVolatility === undefined || output.upperBoundOfAnnualVolatility === undefined) {
    throw new Error('Missing confidence interval of annual volatility in annual_return.py stdout');
  }
  if (output.lowerBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility === undefined || output.upperBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility === undefined) {
    throw new Error('Missing confidence interval of annual drift minus halved squared annual volatility in annual_return.py stdout');
  }
  if (output.sublowerBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility === undefined || output.subupperBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility === undefined) {
    throw new Error('Missing confidence interval of annual drift minus halved squared annual volatility in annual_return.py stdout');
  }
  return output as AnnualReturnPyOutput;
}

const annualReturnPyOutputs = new Map<string, AnnualReturnPyOutput>();

await Promise.all([
  ...configs.map(async config => {
    const stdout = await fs.readFile(`public/${md5Hash(`${config.name} / annual_return.py`)}.txt`, { encoding: 'utf8' });
    annualReturnPyOutputs.set(config.name, annualReturnPyStdoutParser(stdout));
  }),
])

await fs.rm('public/index.html', { force: true });
const indexHTML = createWriteStream('public/index.html', { flags: 'a', encoding: 'utf8' });
indexHTML.write(`
<html>
  <head>
    <title>ETF Analysis</title>
  </head>
  <body>
    <h2>Annual Return Analysis</h2>
    <table border="1">
      <thead>
        <tr>
          <th scope="col">Name</th>
          <th scope="col">No Abnormal Daily Returns</th>
          <th scope="col">Last Date</th>
          <th scope="col">First Date</th>
          <th scope="col">90% CI of Annual Vol</th>
          <th scope="col">Test w/ α = 10%</th>
          <th scope="col">Test w/ α = 25%</th>
          <th scope="col">Stdout</th>
          <th scope="col">Plot</th>
          <th scope="col">Plot (Drawdown Days)</th>
        </tr>
      </thead>
      <tbody>
`);
for (const config of configs) {
  const output = annualReturnPyOutputs.get(config.name);
  if (!output) {
    throw new Error(`Missing annual_return.py output for ${config.name}`);
  }
  indexHTML.write(`
        <tr>
          <th scope="row">${config.name}</th>
          <td>${output.hasAbnormalDailyReturn ? '&#10060;' : '&#9989;'}</td>
          <td>${output.lastDate}</td>
          <td>${output.firstDate}</td>
          <td>[${output.lowerBoundOfAnnualVolatility.toFixed(2)}, ${output.upperBoundOfAnnualVolatility.toFixed(2)}]</td>
          <td>${output.lowerBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility > 0 ? '&#9989;' : '&#10060;'}</td>
          <td>${output.sublowerBoundOfAnnualDriftMinusHalvedSquaredAnnualVolatility > 0 ? '&#9989;' : '&#10060;'}</td>
          <td><a href="${md5Hash(`${config.name} / annual_return.py`)}.txt">Stdout</a></td>
          <td><a href="${md5Hash(`${config.name} / annual_return.py`)}.png">Plot</a></td>
          <td><a href="${md5Hash(`${config.name} / annual_return.py`)}_ddd.png">Plot</a></td>
        </tr>
  `);
}
indexHTML.write(`
      </tbody>
    </table>
  </body>
</html>
`);
indexHTML.end();
