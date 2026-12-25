const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const template = fs.readFileSync('server_4090/templates/index.html', 'utf8');

test('theme changes invalidate cached trajectories and repaint charts and legends', () => {
  const calls = [];
  const context = vm.createContext({
    document: {documentElement:{dataset:{theme:'dark'}},getElementById:()=>null},
    requestAnimationFrame: callback => callback(),
    trainingMetricsData:{}, episodeAnalysisData:{}, episodeFrameCache:{current:{frame_index:7}},
    episodeTrajectoryRenderCache:{},
    renderTrainingMetrics:()=>calls.push('legend'), drawRlinfChart:()=>calls.push('rlinf'),
    drawEpisodeIdleTimeline:(_,frame)=>calls.push(['timeline',frame]),
    drawEpisodeTrajectory:(_,frame)=>calls.push(['trajectory',frame]),
  });
  const start = template.indexOf('const chartPalettes =');
  const end = template.indexOf('\n}',template.indexOf('function metricColors(', start))+2;
  vm.runInContext(template.slice(start,end) + '\n' +
    template.slice(template.indexOf('function applyTheme('), template.indexOf('function toggleTheme(')),context);
  for (const theme of ['light','dark']) {
    calls.length = 0;
    context.episodeTrajectoryRenderCache = {};
    context.applyTheme(theme);
    assert.equal(context.episodeTrajectoryRenderCache,null);
    assert.equal(vm.runInContext('chartPalette.background',context),theme==='light'?'#ffffff':'#07121f');
    assert.deepEqual(calls,['legend','rlinf',['timeline',7],['trajectory',7]]);
  }
});
