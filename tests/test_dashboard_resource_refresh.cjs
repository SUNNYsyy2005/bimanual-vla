const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const template = fs.readFileSync(
  path.join(__dirname, '../server_4090/templates/index.html'), 'utf8',
);
function extract(start, end) {
  const begin = template.indexOf(start);
  assert.ok(begin >= 0);
  const finish = template.indexOf(end, begin);
  assert.ok(finish > begin);
  return template.slice(begin, finish);
}

function dashboard(remoteFailure = false) {
  const requests = [];
  const renders = [];
  const elements = new Map();
  const gpus = [{ index: 0, processes: [], memory_total_mib: 24564, memory_used_mib: 16 }];
  const context = {
    console: { warn() {} }, Date, URLSearchParams, tokenInput: { value: 'test' },
    DASHBOARD_PROFILE: 'simulation', DASHBOARD_BUILD: 'test-build',
    latestStatus: null, latestDatasetLocations: null,
    datasetLocationsRequest: null, datasetLocationsFetchedAt: 0,
    clusterResourcesRequest: null, clusterResourcesQueriedAt: 0,
    gpuResourcesRequest: null, latestGpuInventory: null,
    gpuFailure: false, statusPending: false,
    episodeDatasetData: {},
    pendingDatasetDeleteTasks: new Set(),
    esc: value => String(value),
    document: { querySelectorAll: () => [], getElementById: id => {
      if (!elements.has(id)) elements.set(id, {
        value: '', hidden: true, textContent: '', innerHTML: '',
        insertAdjacentHTML(_, html) { this.innerHTML = html + this.innerHTML; },
      });
      return elements.get(id);
    } },
    api: async endpoint => {
      requests.push(endpoint);
      if (endpoint === '/api/gpus') {
        if (context.gpuFailure) throw new Error('GPU query timed out');
        return {gpus};
      }
      if (endpoint === '/api/status?compact=1') {
        if (context.statusPending) return new Promise(() => {});
        return { gpus: [], datasets: [], config: {} };
      }
      if (remoteFailure) throw new Error('SSH connection timed out');
      return new Promise(() => {});
    },
    mergeDatasetLocationInfo: datasets => datasets,
    fillGpus: items => renders.push(['gpus', items]),
    updateSummaries: data => renders.push(['summary', data.gpus]),
    show: message => { throw new Error(message); },
  };
  for (const name of [
    'mergeLiveCheckpoints', 'handleStorageTasks', 'loadEvalVideoScopes', 'fillDatasets', 'fillTrainingExperiments', 'fillBaseModels',
    'fillExecutionTargets', 'fillCheckpoints', 'fillTasks', 'fillTrainingTasks',
    'fillTransferTasks', 'refreshSelectedLogs', 'fillObservation', 'loadRemoteCheckpoints',
    'loadTransferTasks',
    'loadDatasetEpisodes', 'loadEvalVideos', 'loadTrainingMetrics',
  ]) context[name] = () => {};
  vm.createContext(context);
  vm.runInContext([
    extract('async function loadDatasetLocations(', '\nasync function syncDatasetTo('),
    extract('async function loadClusterResources(', '\nasync function loadGpuResources('),
    extract('async function loadGpuResources(', '\nfunction fillReplacePolicies('),
    extract('async function refreshAll()', '\nfunction setTrainingOutputView('),
  ].join('\n'), context);
  const fill = context.fillGpus;
  context.fillGpus = (...args) => { renders.push(['gpus', args[0]]); return fill(...args); };
  return { context, requests, renders, gpus, elements };
}

test('local GPU refresh completes while remote inventory and Slurm never respond', async () => {
  const { context, requests, renders, gpus } = dashboard();
  let timer;
  try {
    await Promise.race([
      context.refreshAll(),
      new Promise((_, reject) => {
        timer = setTimeout(() => reject(new Error('local refresh blocked on remote query')), 200);
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
  assert.equal(renders[0][0], 'gpus');
  assert.equal(renders[0][1], gpus);
  await context.refreshAll();
  assert.equal(requests.filter(url => url.startsWith('/api/dataset-locations')).length, 1);
  assert.equal(requests.filter(url => url === '/api/cluster-resources').length, 1);
  assert.equal(renders.filter(([kind]) => kind === 'gpus').length, 2);
});

test('remote failures remain isolated and automatic refresh respects the cooldown', async () => {
  const { context, requests, renders } = dashboard(true);
  await context.refreshAll();
  await context.refreshAll();
  assert.equal(renders.filter(([kind]) => kind === 'gpus').length, 2);
  assert.equal(requests.filter(url => url.startsWith('/api/dataset-locations')).length, 1);
  assert.equal(requests.filter(url => url === '/api/cluster-resources').length, 1);
  await context.loadClusterResources();
  assert.equal(requests.filter(url => url === '/api/cluster-resources').length, 2);
});

test('GPU card renders even if the entire status request stalls', async () => {
  const {context, elements} = dashboard();
  context.statusPending = true;
  context.refreshAll();
  await context.loadGpuResources();
  assert.match(elements.get('gpuList').innerHTML, /GPU 0/);
  assert.doesNotMatch(elements.get('gpuList').innerHTML, /nvidia-smi 不可用/);
});

test('GPU errors retain clearly marked previous data instead of reporting a missing driver', async () => {
  const {context, elements} = dashboard();
  await context.loadGpuResources();
  context.gpuFailure = true;
  await context.loadGpuResources();
  assert.match(elements.get('gpuList').innerHTML, /GPU 0/);
  assert.match(elements.get('gpuList').innerHTML, /GPU query timed out/);
  assert.match(elements.get('gpuList').innerHTML, /上次成功查询/);
  assert.doesNotMatch(elements.get('gpuList').innerHTML, /nvidia-smi 不可用/);
});

test('overview limits activity to five rows and escapes task names', () => {
  const elements = {activityTitle: {}, activityCount: {}, overviewActivity: {}};
  const context = {document: {getElementById: id => elements[id]}};
  vm.runInNewContext(
    extract('function esc(value)', '\nfunction shortPath(') +
    extract('function renderActivity(', '\nfunction updateSummaries('), context);
  const task = {type: 'train', state: 'waiting_gpu', metadata: {exp_name: '<trial>', execution_target: 'H100'}};
  context.renderActivity(Array(6).fill(task));
  assert.equal(elements.activityCount.textContent, '显示 5 / 6');
  assert.equal(elements.overviewActivity.innerHTML.match(/activity-row/g).length, 5);
  assert.match(elements.overviewActivity.innerHTML, /&lt;trial&gt;/);
  assert.doesNotMatch(elements.overviewActivity.innerHTML, /<trial>/);
  context.renderActivity([], [{...task, state:'completed'}]);
  assert.equal(elements.activityTitle.textContent, '最近任务');
  assert.match(elements.overviewActivity.innerHTML, /已完成/);
  context.renderActivity([]);
  assert.equal(elements.activityTitle.textContent, '活跃任务');
  assert.match(elements.overviewActivity.innerHTML, /当前没有活跃任务/);
});

test('GPU stop requires an eligible live row and confirmation', async () => {
  const {context, elements, gpus} = dashboard();
  gpus[0].uuid = 'GPU-test';
  gpus[0].processes = [{pid: 123, start_ticks: '456'}, {pid: 999}];
  context.fillGpus(gpus);
  const list = elements.get('gpuList');
  assert.match(list.innerHTML, /结束进程/);
  assert.doesNotMatch(list.innerHTML, /data-pid="999"/);
  context.fillGpus(gpus, 'old');
  assert.doesNotMatch(list.innerHTML, /结束进程/);
  const button = {dataset: {gpuId: 'GPU-test', pid: '123', start: '456', force: '0'},
    parentElement: {textContent: 'PID 123'}};
  let body;
  context.api = async (_, options) => { body = JSON.parse(options.body); return {exited: true}; };
  context.loadGpuResources = async () => {};
  context.show = () => {};
  context.window = {confirm: () => false};
  await context.stopGpuProcess(button);
  assert.equal(body, undefined);
  context.window.confirm = () => true;
  await context.stopGpuProcess(button);
  assert.deepEqual(body, {gpu_uuid: 'GPU-test', pid: 123, start_ticks: '456', force: false});
});
