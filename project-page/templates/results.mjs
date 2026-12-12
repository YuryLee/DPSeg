import fs from 'node:fs';

// The two versioned tables have fixed columns with no embedded delimiters.
// Refuse schema changes rather than publishing misaligned rows.
function readTable(name, header) {
  const path = new URL('../../docs/results/course_' + name + '_swinl_current.csv', import.meta.url);
  const [columns, ...rows] = fs.readFileSync(path, 'utf8').trim().split(/\r?\n/);
  if (columns !== header || rows.length !== 5) throw new Error('Unexpected result table: ' + name);
  return rows.map((row, i) => {
    const parts = row.split(',');
    if (parts.length !== columns.split(',').length || !parts[0].startsWith('S' + i + '：')) {
      throw new Error('Unexpected ablation row: ' + row);
    }
    return parts;
  });
}

const accuracy = readTable('ablation', '方法,AP_s,AR_s,AP,合并策略,结果来源,CSV_SHA256');
const efficiency = readTable('efficiency', '配置,参数量_M,推理权重_MiB,平均耗时_ms,FPS');
const labels = ['rowBase', 'rowFusion', 'rowPoint', 'rowProbability', 'rowTile'];

export const records = accuracy.map((acc, i) => {
  const cost = efficiency[i];
  const scores = acc.slice(1, 4).map(Number);
  const timing = cost.slice(1).map(Number);
  if (acc[0] !== cost[0] || scores.some(v => !(v > 0 && v <= 1)) ||
      timing.some(v => !Number.isFinite(v) || v <= 0) || Math.abs(timing[2] * timing[3] - 1000) > 0.1) {
    throw new Error('Invalid or inconsistent results for S' + i);
  }
  return {stage:'S' + i, label:labels[i], scores, timing};
});

export function exportCSV() {
  return ['stage,mask_ap_small,mask_ar_small,mask_ap,parameters_M,inference_MiB,ms_per_image,fps',
    ...records.map(({stage, scores, timing}) => [stage, ...scores, ...timing].join(','))].join('\n') + '\n';
}

export function renderResults(words) {
  const msg = key => '<span data-i18n="' + key + '">' + words[key] + '</span>';
  const stats = records[4].scores.map((value, i) =>
    '<div><b>' + value.toFixed(4) + '</b>' + msg(['statAPs','statARs','statAP'][i]) + '</div>').join('');
  const rows = records.map(({stage, label, scores, timing}) => {
    const metrics = [...scores.map(n => n.toFixed(4)), timing[0].toFixed(3), timing[2].toFixed(1), timing[3].toFixed(2)];
    const bars = [...scores, timing[0]/500, timing[2]/5000, timing[3]/2.5];
    return '<tr' + (stage === 'S4' ? ' class="best"' : '') + '>' +
      '<th scope="row" style="--bar:' + (scores[0]*100).toFixed(2) + '%"><span class="stage">' + stage + '</span>' + msg(label) + '</th>' +
      metrics.map((n, i) => '<td style="--value:' + (bars[i]*100).toFixed(2) + '%">' + n + '</td>').join('') +
      '</tr>';
  }).join('\n');
  const indicator = (index, label) => '<th scope="col"><button type="button" data-metric="' + index +
    '" aria-pressed="' + (index === 0) + '">' + label + '</button></th>';
  return '<div class="stats">' + stats + '<div><b>2,112</b>' + msg('statN') + '</div></div>' +
    '<p class="intro">' + msg('resultsText') + '</p>' +
    '<div class="metric-heading"><h3>' + msg('resultsCaption') + '</h3>' +
    '<span class="fine metric-hint">' + msg('metricHint') + '</span>' +
    '<div class="metric-tabs"><button type="button" aria-pressed="true" data-table="accuracy">' + msg('precisionTab') + '</button>' +
    '<button type="button" aria-pressed="false" data-table="time">' + msg('timeTab') + '</button></div></div>' +
    '<div class="table-scroll"><table id="metrics" data-active="0" data-table="accuracy"><caption class="sr-only">' + msg('resultsCaption') + '</caption>' +
    '<thead><tr><th scope="col">' + msg('config') + '</th>' +
    [ 'AP<sub>s</sub>', 'AR<sub>s</sub>', 'AP', msg('params'), msg('ms'), 'FPS' ].map((label,i) => indicator(i,label)).join('') +
    '</tr></thead><tbody>' + rows + '</tbody></table></div>';
}
