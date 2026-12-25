const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync('server_4090/templates/index.html','utf8');

test('switching log selection ignores a delayed reply and coalesces refreshes', async () => {
  const output = {textContent:'', scrollTop:0, scrollHeight:0, clientHeight:0};
  const pending = [];
  const context = vm.createContext({
    selectedTaskLogs:{}, innerWidth:1200, showModule(){}, setTrainingLogSelection(){},
    setTrainingOutputView(){}, api:()=>new Promise(resolve=>pending.push(resolve)),
    document:{getElementById:id=>id==='trainMetricsTask'?{options:[]}:output},
  });
  vm.runInContext(html.slice(html.indexOf('function taskLogTarget('),html.indexOf('async function refreshSelectedLogs(')),context);
  const first=context.loadLog('one');
  const second=context.loadLog('two');
  await context.loadLog('two','training',{quiet:true});
  assert.equal(pending.length,2);
  pending[1]({log:'second job'});
  await second;
  pending[0]({log:'first job'});
  await first;
  assert.equal(output.textContent,'second job');
  assert.equal(context.selectedTaskLogs.training,'two');
});

test('the episode list follows the last dataset selected', async () => {
  const pending = [], editor={value:'first'}, rendered=[];
  const context=vm.createContext({
    document:{getElementById:id=>id==='editorDataset'?editor:null},
    episodeLimit:25, clearEpisodeMedia(){}, renderDatasetEventSemantics(){},
    renderEpisodeRows(){rendered.push(context.episodeDatasetData.id);},
    api:()=>new Promise(resolve=>pending.push(resolve)),
  });
  vm.runInContext(html.slice(html.indexOf('let episodeListPending'),html.indexOf('function renderEpisodeRows(')),context);
  const first=context.loadDatasetEpisodes(0);
  editor.value='second';
  const second=context.loadDatasetEpisodes(0);
  pending[1]({id:'second'});
  await second;
  pending[0]({id:'first'});
  await first;
  assert.deepEqual(rendered,['second']);
});

test('merge the same local checkpoint but keep remote paths and indexed metadata', () => {
  const context=vm.createContext({});
  vm.runInContext(html.slice(html.indexOf('function checkpointIdentity('),html.indexOf('let rlinfModelsRequest=')),context);
  const indexed=[{node:'local_disk_3',path:'/a',size_bytes:32,dataset_ids:['demo'],action_contract:{arm:'left'}},
    {node:'h100',path:'/a'},{node:'local_4090',path:'/b'}];
  const rows=context.mergeCheckpointSources(indexed,[{node:'local_4090',path:'/a',size_bytes:null,dataset_ids:[],action_contract:{},step:0}]);
  assert.equal(rows.length,3);
  assert.equal(rows[0].size_bytes,32);
  assert.equal(rows[0].step,0);
  assert.equal(rows[0].dataset_ids[0],'demo');
  assert.equal(rows[0].action_contract.arm,'left');
  assert.equal(rows[0].node,'local_disk_3');
  assert.equal(rows[1].node,'h100');
});

test('refresh changed storage after completion without resetting the page', () => {
  const updates=[];
  const context=vm.createContext({loadStorageItems:(...args)=>updates.push(args),loadRlinfModels:()=>updates.push('models')});
  vm.runInContext(html.slice(html.indexOf('const storagePageOffsets='),html.indexOf('async function refreshStorageItems(')),context);
  vm.runInContext("storagePageOffsets.set('rlinf',25)",context);
  context.watchStorageTask('one','rlinf','training');
  context.handleStorageTasks([{id:'one',state:'running'}]);
  assert.equal(updates.length,0);
  for(let i=0;i<2;i++)context.handleStorageTasks([{id:'one',state:'completed'}]);
  assert.deepEqual(updates,[['rlinf','training',25],'models']);
});
