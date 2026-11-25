import ast
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tokenize
import unittest

from thermal_mosaic.map_explorer_ui import HTML, SCRIPT, write_map_explorer_ui


HARNESS = r'''
const assert=require('node:assert/strict');
class Element{
 constructor(id=''){this.id=id;this.value='';this.children=[];this.hidden=false;this.checked=true;this.textContent='';this.attributes={};this.events={};this.classList={toggle(){}};this.readyState=1;this.duration=100;this.currentTime=0;}
 append(...items){this.children.push(...items);if(this.id==='model'&&!this.value&&items[0])this.value=items[0].value;}
 replaceChildren(...items){this.children=items;}
 setAttribute(key,value){this.attributes[key]=value;}
 addEventListener(key,fn){this.events[key]=fn;}
 getBoundingClientRect(){return {left:0,top:0,width:600,height:400};}
 getContext(){return new Proxy({measureText:value=>({width:value.length*6})},{get:(target,key)=>target[key]||(()=>{})});}
 setPointerCapture(){}
 remove(){}
}
const elements=new Map();
const document={getElementById:id=>{if(!elements.has(id))elements.set(id,new Element(id));return elements.get(id);},createElement:name=>new Element(name)};
const location={href:'http://127.0.0.1:9876/',origin:'http://127.0.0.1:9876'};
const window={devicePixelRatio:1,addEventListener(){}};
const requestAnimationFrame=fn=>fn();
class Image{set src(value){this.url=value;queueMicrotask(()=>this.onload());}}
const calls=[];
let responder=async url=>{
 if(url.pathname==='/api/meta')return {scope:'Registered keyframes only',models:[{model_id:8,label:'Example model',preview_url:'/assets/map.png',width:1000,height:800,frame_count:3}],video:{url:'/video',available:true,duration_seconds:100},explanation_url:'/assets/explanation.html',counts:{mapped:3}};
 if(url.pathname==='/api/predictions')return {model_id:8,predictions:[{id:'p1',frame_id:4,relative_seconds:2,polygon_map:[[10,10],[20,10],[20,20]],box_xyxy:[1,2,3,4]},{id:'p2',frame_id:9,relative_seconds:6,polygon_map:[[20,20],[30,20],[30,30]],box_xyxy:[1,2,3,4]}]};
 if(url.pathname==='/api/query')return {model_id:8,x:Number(url.searchParams.get('x')),y:Number(url.searchParams.get('y')),source_frame_id:4,plane_uv:[.1,.2],total:2,frames:[{frame_id:4,relative_seconds:2,thumbnail_url:'/assets/f4.jpg',native_xy:[11,21],mapping_mask_valid:false,is_source:true},{frame_id:9,relative_seconds:6,thumbnail_url:'/assets/f9.jpg',mapping_mask_valid:true,is_source:false}]};
 if(url.pathname==='/api/frame')return {model_id:8,frame_id:Number(url.searchParams.get('frame_id')),relative_seconds:2,width:640,height:512,image_url:'/assets/native.png',query_pixel:[11.5,21.5],predictions:[{label:'car',score:.9,box_xyxy:[4,5,20,30]}],map_footprint:[[1,1],[2,1],[2,2]]};
 if(url.pathname==='/api/unproject')return {valid:true,map_xy:[40.5,60.5]};
 throw Error('Unexpected URL '+url);
};
async function fetch(url,options){calls.push({url:new URL(url),options});const body=await responder(new URL(url));return {ok:true,json:async()=>body};}
'''


class MapExplorerUITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="map-explorer-ui-")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def run_js(self, assertions):
        candidate = Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node"
        binary = os.environ.get("NODE_BINARY") or shutil.which("node") or (str(candidate) if candidate.is_file() else None)
        if binary is None:
            self.skipTest("Node.js is unavailable for the client behavior test.")
        script = SCRIPT.rsplit("start();", 1)[0]
        result = subprocess.run([binary,"-"],input=HARNESS+script+"\n(async()=>{\n"+assertions+"\n})().catch(error=>{console.error(error);process.exitCode=1;});",text=True,capture_output=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_writes_only_static_ui_and_escapes_title(self):
        marker = self.root/"source.json"
        marker.write_text('{"unchanged":true}')
        digest = hashlib.sha256(marker.read_bytes()).hexdigest()
        title = '</title><script>alert("not executed")</script>'
        path = write_map_explorer_ui(self.root,title)
        page = path.read_text()
        self.assertEqual(path,self.root/"index.html")
        self.assertNotIn(title,page)
        self.assertIn('&lt;/title&gt;&lt;script&gt;',page)
        self.assertEqual(hashlib.sha256(marker.read_bytes()).hexdigest(),digest)
        self.assertEqual({p.name for p in self.root.iterdir()},{"index.html","source.json"})
        self.assertNotIn("__SCRIPT__",page)
        self.assertNotIn("__STYLE__",page)

    def test_output_symlinks_and_invalid_titles_rejected(self):
        target = self.root/"preserve.html"
        target.write_text("keep")
        (self.root/"index.html").symlink_to(target)
        with self.assertRaisesRegex(ValueError,"Unsafe explorer"):
            write_map_explorer_ui(self.root)
        self.assertEqual(target.read_text(),"keep")
        for title in (None,"",42,"  "):
            with self.assertRaisesRegex(ValueError,"title"):
                write_map_explorer_ui(self.root,title)

    def test_static_control_targets_scope_and_read_only_api(self):
        ids = re.findall(r'\bid="([^"]+)"',HTML)
        self.assertEqual(len(ids),len(set(ids)))
        for identifier in re.findall(r"\$\('([^']+)'\)",SCRIPT):
            self.assertIn(identifier,ids)
        self.assertNotIn("innerHTML",SCRIPT)
        self.assertNotIn("eval(",SCRIPT)
        self.assertNotIn("XMLHttpRequest",SCRIPT)
        self.assertNotIn("https://",HTML)
        self.assertIn('sandbox=""',HTML)
        self.assertIn("Playback does not infer a camera pose",HTML)
        self.assertIn("Only registered keyframes",HTML)
        self.assertIn("not 3D object extents",HTML)
        self.assertIn("same-origin",SCRIPT)
        self.assertNotIn("method:'POST'",SCRIPT)

    def test_coordinates_filters_urls_and_empty_selection(self):
        self.run_js(r'''
assert.equal(safeURL('https://example.com/secret'),null);
assert.equal(safeURL('//example.com/secret'),null);
assert.equal(safeURL('/\\example.com/secret'),null);
assert.equal(safeURL('javascript:alert(1)'),null);
assert.equal(safeURL('/assets/image.png'),'http://127.0.0.1:9876/assets/image.png');
state.view={scale:2,x:10,y:20};assert.deepEqual(mapPoint([31,61]),[10.5,20.5]);
assert.equal(clock(65.25),'1:05.25');assert.equal(clock(null),'time unavailable');
$('time-start').value='0';$('time-end').value='5';
state.predictions=[{frame_id:1,relative_seconds:2},{frame_id:2,relative_seconds:4},{frame_id:1,relative_seconds:9}];
$('prediction-mode').value='all';assert.equal(visiblePredictions().length,2);
$('prediction-mode').value='selected';assert.equal(visiblePredictions().length,0);
state.frame={frame_id:1};assert.equal(visiblePredictions().length,1);
$('time-end').value='-1';assert.equal(filterRange().valid,false);assert.equal(visiblePredictions().length,0);
$('time-start').value='';$('time-end').value='';assert.equal(visiblePredictions().length,2);
$('show-predictions').checked=false;assert.equal(visiblePredictions().length,0);
''')

    def test_start_query_frame_marker_video_and_reverse_mapping(self):
        self.run_js(r'''
await start();
assert.equal(state.model.model_id,8);assert.equal(state.predictions.length,2);assert.equal($('prediction-mode').value,'all');
assert.equal($('video').src,'http://127.0.0.1:9876/video');
await queryMap(20.5,30.5);
assert.equal(state.frame.frame_id,4);assert.equal($('prediction-mode').value,'selected');
assert.equal(visiblePredictions().length,1);assert.deepEqual(state.frame.query_pixel,[11.5,21.5]);
assert.match($('frame-status').textContent,/excluded from stitching/);
assert.equal($('source-badge').textContent,'Displayed source · frame 4');
assert.equal($('native').width,640);assert.equal($('native').height,512);
const frameCall=calls.find(item=>item.url.pathname==='/api/frame');assert.equal(frameCall.url.searchParams.get('x'),'20.5');assert.equal(frameCall.url.searchParams.get('y'),'30.5');
seekVideo();assert.equal($('video').currentTime,2);
const previous=state.frame;$('video').currentTime=9;$('video').events.timeupdate();assert.equal(state.frame,previous);
await $('native').events.click({clientX:300,clientY:200});
const reverse=calls.find(item=>item.url.pathname==='/api/unproject');assert.equal(reverse.url.searchParams.get('x'),'320');assert.equal(reverse.url.searchParams.get('y'),'256');
assert.deepEqual(state.query,{x:40.5,y:60.5});
$('time-start').value='3';$('time-end').value='8';renderResults();assert.equal($('result-count').textContent,'1');
assert.equal(calls.every(item=>item.options.credentials==='same-origin'&&!item.options.method),true);
''')

    def test_stale_query_responses_and_model_changes_do_not_replace_current_state(self):
        self.run_js(r'''
await start();const originalResponder=responder;const pending=new Map();
responder=url=>url.pathname==='/api/query'?new Promise(resolve=>pending.set(Number(url.searchParams.get('x')),resolve)):originalResponder(url);
const first=queryMap(10,10),second=queryMap(20,20);
pending.get(20)({model_id:8,x:20,y:20,source_frame_id:null,frames:[],total:0});await second;
pending.get(10)({model_id:8,x:10,y:10,source_frame_id:44,frames:[],total:0});await first;
assert.equal(state.queryResult.x,20);assert.match($('source-badge').textContent,/No displayed source/);
const third=queryMap(30,30);await chooseModel();pending.get(30)({model_id:8,x:30,y:30,source_frame_id:44,frames:[],total:0});await third;
assert.equal(state.queryResult,null);assert.equal(state.query,null);assert.equal(state.frame,null);
''')

    def test_comment_and_docstring_free(self):
        import thermal_mosaic.map_explorer_ui as module
        source = Path(module.__file__).read_text()
        self.assertFalse([token for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type==tokenize.COMMENT])
        for item in ast.walk(ast.parse(source)):
            if isinstance(item,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                self.assertIsNone(ast.get_docstring(item))


if __name__ == "__main__":
    unittest.main()
