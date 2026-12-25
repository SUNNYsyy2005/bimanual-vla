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
