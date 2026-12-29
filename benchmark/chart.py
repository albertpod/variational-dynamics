import csv
import json
import pathlib

P = pathlib.Path(__file__).resolve().parent
data = list(csv.DictReader(open(P / "results/summary.csv")))
(P / "comparison.html").write_text(
    """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
body{margin:0;font:14px var(--font-sans,system-ui);color:var(--foreground,#172438)}header,.row,.key{display:flex;align-items:center;gap:8px}header{justify-content:space-between;flex-wrap:wrap}select{padding:6px;color:inherit;background:var(--background,#fff);border:1px solid var(--border,#aaa);border-radius:6px}strong{font-size:16px}.key{margin:13px 0 4px;font-size:12px;flex-wrap:wrap}.key span:before{content:'';display:inline-block;width:14px;height:8px;margin-right:6px;background:var(--chart-2,#00847c)}.key span:last-child:before{background:var(--chart-4,#987855)}.row{height:40px;border-bottom:1px solid var(--border,#ddd)}label{width:135px}.tracks{flex:1}.tracks div{background:var(--secondary,#e5e8ea);height:9px;margin:3px 0;border-radius:3px}.tracks i{display:block;height:9px;border-radius:3px}.n{width:66px;text-align:right;font-variant-numeric:tabular-nums}footer{font-size:12px;opacity:.86;line-height:1.5;margin-top:12px}@media(max-width:480px){label{font-size:12px;width:104px}.row{gap:5px}}
</style></head><body><header><strong></strong><select aria-label="Regime"><option value="ALL">All four regimes</option><option value="heavy_precision">Heavy</option><option value="fast_high_gain">High gain</option><option value="midflight_release">Payload drop</option><option value="severe_noise_shift">Noise shift</option></select></header><div class="key"><span>Window average</span><span>Continuous settling check</span></div><main></main><footer>The first measure averages error and speed over the last 15 ticks. The stricter check requires less than 2 cm and 4 cm/s at each of those ticks, with swing at or below 40° at every 4 ms simulator step.</footer>
<script>const d=DATA,s=document.querySelector('select');const names={structured_unc:'Structured LR',joint_ekf:'Joint EKF',mean_field_lr:'Mean field + LR',structured_ce:'LR + CE control',structured_raw:'Raw structured',mean_field:'Raw mean field',static_vmp:'Static VMP',oracle:'Oracle'};
function draw(){let n=s.value==='ALL'?80:20;document.querySelector('strong').textContent='Successful landings out of '+n;
document.querySelector('main').innerHTML=Object.entries(names).map(([k,v])=>{let r=d.find(x=>x.regime===s.value&&x.method===k);
return '<div class="row"><label>'+v+'</label><div class="tracks"><div><i style="width:'+100*r.success/n+'%;background:var(--chart-2,#00847c)"></i></div><div><i style="width:'+100*r.sustained/n+'%;background:var(--chart-4,#987855)"></i></div></div><span class="n">'+r.success+' / '+r.sustained+'</span></div>'}).join('')}s.onchange=draw;draw()</script></body></html>""".replace(
        "DATA", json.dumps(data)
    ).replace("Continuous settling check", "All 15 ticks")
)
