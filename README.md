# NEXUS: choosing the cheapest model update that is good enough

A forecasting model learns from the past. When the world changes, its forecasts get worse. Then someone has to decide: adjust it a little, or train a new one?

NEXUS makes that decision with statistical tests. It watches a small neural network, raises an alarm when the forecasts go wrong, and uses the **cheapest repair that passes two tests**, or retrains if no cheaper repair does. This project measures how well that works and **whether the tests can be trusted when each observation depends on the previous ones**, as in most real time series.

**What came out**

- **The tests are often not trustworthy.** They work for independent data. When calm and wild periods alternate, as in stock markets, a test meant to be wrong 5% of the time can be wrong about 25% of the time. The standard remedy, a block bootstrap, hardly helps.
- **As a safety check, NEXUS works in most simulated cases.** It rarely puts a bad cheap repair into use, and it needs less training than always building a new model.
- **It is not the most accurate method.** Simpler alternatives gave better forecasts, and they are reported as winning.

## How it works

<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="750" height="680" viewBox="0 0 750 680" content='&lt;mxfile&gt;&lt;diagram name="NEXUS loop" id="loop"&gt;&lt;mxGraphModel page="0" background="#ffffff"&gt;&lt;root&gt;&lt;mxCell id="0"/&gt;&lt;mxCell id="1" parent="0"/&gt;&lt;mxCell id="A" value="Forecast with a&amp;lt;br&amp;gt;90% interval" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#dae8fc;strokeColor=#6c8ebf;fontColor=#000000;fontSize=14;" vertex="1" parent="1"&gt;&lt;mxGeometry x="220" y="20" width="220" height="60" as="geometry"/&gt;&lt;/mxCell&gt;&lt;mxCell id="B" value="Watch the errors" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#dae8fc;strokeColor=#6c8ebf;fontColor=#000000;fontSize=14;" vertex="1" parent="1"&gt;&lt;mxGeometry x="220" y="130" width="220" height="50" as="geometry"/&gt;&lt;/mxCell&gt;&lt;mxCell id="C" value="Collect new data" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#666666;fontColor=#000000;fontSize=14;" vertex="1" parent="1"&gt;&lt;mxGeometry x="220" y="240" width="220" height="50" as="geometry"/&gt;&lt;/mxCell&gt;&lt;mxCell id="D" value="Step 1: recalibrate&amp;lt;br&amp;gt;passes both tests?" style="rhombus;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontColor=#000000;fontSize=14;" vertex="1" parent="1"&gt;&lt;mxGeometry x="200" y="330" width="260" height="100" as="geometry"/&gt;&lt;/mxCell&gt;&lt;mxCell id="E" value="Step 2: fine-tune&amp;lt;br&amp;gt;passes both tests?" style="rhombus;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontColor=#000000;fontSize=14;" vertex="1" parent="1"&gt;&lt;mxGeometry x="200" y="470" width="260" height="100" as="geometry"/&gt;&lt;/mxCell&gt;&lt;mxCell id="F" value="Step 3: retrain" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#f8cecc;strokeColor=#b85450;fontColor=#000000;fontSize=14;" vertex="1" parent="1"&gt;&lt;mxGeometry x="220" y="610" width="220" height="50" as="geometry"/&gt;&lt;/mxCell&gt;&lt;mxCell id="G" value="Use it" style="rounded=0;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontColor=#000000;fontSize=14;" vertex="1" parent="1"&gt;&lt;mxGeometry x="540" y="495" width="140" height="50" as="geometry"/&gt;&lt;/mxCell&gt;&lt;mxCell id="e0" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;strokeColor=#000000;fontColor=#000000;fontSize=12;labelBackgroundColor=#ffffff;exitX=0.5;exitY=1;entryX=0.5;entryY=0;" edge="1" parent="1" source="A" target="B"&gt;&lt;mxGeometry relative="1" as="geometry"&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id="e1" value="alarm" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;strokeColor=#000000;fontColor=#000000;fontSize=12;labelBackgroundColor=#ffffff;exitX=0.5;exitY=1;entryX=0.5;entryY=0;" edge="1" parent="1" source="B" target="C"&gt;&lt;mxGeometry relative="1" as="geometry"&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id="e2" value="all normal" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;strokeColor=#000000;fontColor=#000000;fontSize=12;labelBackgroundColor=#ffffff;exitX=0;exitY=0.5;entryX=0;entryY=0.5;" edge="1" parent="1" source="B" target="A"&gt;&lt;mxGeometry relative="1" as="geometry"&gt;&lt;Array as="points"&gt;&lt;mxPoint x="170" y="155"/&gt;&lt;mxPoint x="170" y="50"/&gt;&lt;/Array&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id="e3" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;strokeColor=#000000;fontColor=#000000;fontSize=12;labelBackgroundColor=#ffffff;exitX=0.5;exitY=1;entryX=0.5;entryY=0;" edge="1" parent="1" source="C" target="D"&gt;&lt;mxGeometry relative="1" as="geometry"&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id="e4" value="no" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;strokeColor=#000000;fontColor=#000000;fontSize=12;labelBackgroundColor=#ffffff;exitX=0.5;exitY=1;entryX=0.5;entryY=0;" edge="1" parent="1" source="D" target="E"&gt;&lt;mxGeometry relative="1" as="geometry"&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id="e5" value="no" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;strokeColor=#000000;fontColor=#000000;fontSize=12;labelBackgroundColor=#ffffff;exitX=0.5;exitY=1;entryX=0.5;entryY=0;" edge="1" parent="1" source="E" target="F"&gt;&lt;mxGeometry relative="1" as="geometry"&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id="e6" value="yes" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;strokeColor=#000000;fontColor=#000000;fontSize=12;labelBackgroundColor=#ffffff;exitX=1;exitY=0.5;entryX=0.5;entryY=0;" edge="1" parent="1" source="D" target="G"&gt;&lt;mxGeometry relative="1" as="geometry"&gt;&lt;Array as="points"&gt;&lt;mxPoint x="610" y="380"/&gt;&lt;/Array&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id="e7" value="yes" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;strokeColor=#000000;fontColor=#000000;fontSize=12;labelBackgroundColor=#ffffff;exitX=1;exitY=0.5;entryX=0;entryY=0.5;" edge="1" parent="1" source="E" target="G"&gt;&lt;mxGeometry relative="1" as="geometry"&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id="e8" value="" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;strokeColor=#000000;fontColor=#000000;fontSize=12;labelBackgroundColor=#ffffff;exitX=1;exitY=0.5;entryX=0.5;entryY=1;" edge="1" parent="1" source="F" target="G"&gt;&lt;mxGeometry relative="1" as="geometry"&gt;&lt;Array as="points"&gt;&lt;mxPoint x="610" y="635"/&gt;&lt;/Array&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;mxCell id="e9" value="keep forecasting" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;strokeColor=#000000;fontColor=#000000;fontSize=12;labelBackgroundColor=#ffffff;exitX=1;exitY=0.5;entryX=1;entryY=0.5;" edge="1" parent="1" source="G" target="A"&gt;&lt;mxGeometry relative="1" as="geometry"&gt;&lt;Array as="points"&gt;&lt;mxPoint x="720" y="520"/&gt;&lt;mxPoint x="720" y="50"/&gt;&lt;/Array&gt;&lt;/mxGeometry&gt;&lt;/mxCell&gt;&lt;/root&gt;&lt;/mxGraphModel&gt;&lt;/diagram&gt;&lt;/mxfile&gt;' xmlns:c2pa="http://c2pa.org/manifest">
<defs><marker id="a" markerWidth="10" markerHeight="10" refX="9" refY="4" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L9,4 L0,8 L2,4 Z" fill="#000"/></marker></defs>
<rect width="750" height="680" fill="#ffffff"/>
<polyline fill="none" stroke="#000" marker-end="url(#a)" points="330,80 330,130"/>
<polyline fill="none" stroke="#000" marker-end="url(#a)" points="330,180 330,240"/>
<polyline fill="none" stroke="#000" marker-end="url(#a)" points="220,155 170,155 170,50 220,50"/>
<polyline fill="none" stroke="#000" marker-end="url(#a)" points="330,290 330,330"/>
<polyline fill="none" stroke="#000" marker-end="url(#a)" points="330,430 330,470"/>
<polyline fill="none" stroke="#000" marker-end="url(#a)" points="330,570 330,610"/>
<polyline fill="none" stroke="#000" marker-end="url(#a)" points="460,380 610,380 610,495"/>
<polyline fill="none" stroke="#000" marker-end="url(#a)" points="460,520 540,520"/>
<polyline fill="none" stroke="#000" marker-end="url(#a)" points="440,635 610,635 610,545"/>
<polyline fill="none" stroke="#000" marker-end="url(#a)" points="680,520 720,520 720,50 440,50"/>
<rect x="220" y="20" width="220" height="60" fill="#dae8fc" stroke="#6c8ebf"/>
<text x="330.0" y="46.5" font-family="Helvetica,Arial,sans-serif" font-size="14" text-anchor="middle">Forecast with a</text>
<text x="330.0" y="63.5" font-family="Helvetica,Arial,sans-serif" font-size="14" text-anchor="middle">90% interval</text>
<rect x="220" y="130" width="220" height="50" fill="#dae8fc" stroke="#6c8ebf"/>
<text x="330.0" y="160.0" font-family="Helvetica,Arial,sans-serif" font-size="14" text-anchor="middle">Watch the errors</text>
<rect x="220" y="240" width="220" height="50" fill="#f5f5f5" stroke="#666666"/>
<text x="330.0" y="270.0" font-family="Helvetica,Arial,sans-serif" font-size="14" text-anchor="middle">Collect new data</text>
<polygon points="330.0,330 460,380.0 330.0,430 200,380.0" fill="#fff2cc" stroke="#d6b656"/>
<text x="330.0" y="376.5" font-family="Helvetica,Arial,sans-serif" font-size="14" text-anchor="middle">Step 1: recalibrate</text>
<text x="330.0" y="393.5" font-family="Helvetica,Arial,sans-serif" font-size="14" text-anchor="middle">passes both tests?</text>
<polygon points="330.0,470 460,520.0 330.0,570 200,520.0" fill="#fff2cc" stroke="#d6b656"/>
<text x="330.0" y="516.5" font-family="Helvetica,Arial,sans-serif" font-size="14" text-anchor="middle">Step 2: fine-tune</text>
<text x="330.0" y="533.5" font-family="Helvetica,Arial,sans-serif" font-size="14" text-anchor="middle">passes both tests?</text>
<rect x="220" y="610" width="220" height="50" fill="#f8cecc" stroke="#b85450"/>
<text x="330.0" y="640.0" font-family="Helvetica,Arial,sans-serif" font-size="14" text-anchor="middle">Step 3: retrain</text>
<rect x="540" y="495" width="140" height="50" fill="#d5e8d4" stroke="#82b366"/>
<text x="610.0" y="525.0" font-family="Helvetica,Arial,sans-serif" font-size="14" text-anchor="middle">Use it</text>
<rect x="332.75" y="204" width="38.5" height="15" fill="#fff"/><text x="352" y="216" font-family="Helvetica,Arial,sans-serif" font-size="12" text-anchor="middle">alarm</text>
<rect x="92.5" y="94" width="71.0" height="15" fill="#fff"/><text x="128" y="106" font-family="Helvetica,Arial,sans-serif" font-size="12" text-anchor="middle">all normal</text>
<rect x="336.5" y="444" width="19.0" height="15" fill="#fff"/><text x="346" y="456" font-family="Helvetica,Arial,sans-serif" font-size="12" text-anchor="middle">no</text>
<rect x="336.5" y="584" width="19.0" height="15" fill="#fff"/><text x="346" y="596" font-family="Helvetica,Arial,sans-serif" font-size="12" text-anchor="middle">no</text>
<rect x="477.25" y="358" width="25.5" height="15" fill="#fff"/><text x="490" y="370" font-family="Helvetica,Arial,sans-serif" font-size="12" text-anchor="middle">yes</text>
<rect x="477.25" y="498" width="25.5" height="15" fill="#fff"/><text x="490" y="510" font-family="Helvetica,Arial,sans-serif" font-size="12" text-anchor="middle">yes</text>
<rect x="525.0" y="28" width="110.0" height="15" fill="#fff"/><text x="580" y="40" font-family="Helvetica,Arial,sans-serif" font-size="12" text-anchor="middle">keep forecasting</text>
<metadata><c2pa:manifest>AAAWgmp1bWIAAAAeanVtZGMycGEAEQAQgAAAqgA4m3EDYzJwYQAAABZcanVtYgAAAEdqdW1kYzJtYQARABCAAACqADibcQN1cm46YzJwYTo1ODQyMDczMi03NThlLTQ5YzUtODVhYS1jMGZlZDZlNDIxMWIAAAADl2p1bWIAAAApanVtZGMyYXMAEQAQgAAAqgA4m3EDYzJwYS5hc3NlcnRpb25zAAAAALxqdW1iAAAARGp1bWRjYm9yABEAEIAAAKoAOJtxE2MycGEuaW5ncmVkaWVudC52MwAAAAAYYzJzaJ1JqS7Mb4Wo1OKrs8pUgSgAAABwY2JvcqNpZGM6Zm9ybWF0bWltYWdlL3N2Zyt4bWxqaW5zdGFuY2VJRHgseG1wOmlpZDpmYTJhYTgyNC1lNWU0LTRhNmMtOTQ3ZC1kODFkZjAyNTJmNzNscmVsYXRpb25zaGlwaHBhcmVudE9mAAAB4mp1bWIAAABBanVtZGNib3IAEQAQgAAAqgA4m3ETYzJwYS5hY3Rpb25zLnYyAAAAABhjMnNoiLuEISYiTZUbwjzUnExnMQAAAZljYm9yomdhY3Rpb25zgqJmYWN0aW9ua2MycGEub3BlbmVkanBhcmFtZXRlcnOha2luZ3JlZGllbnRzgaJjdXJseC1zZWxmI2p1bWJmPWMycGEuYXNzZXJ0aW9ucy9jMnBhLmluZ3JlZGllbnQudjNkaGFzaFggTDe9nV4cXUNtQfqMQFfQNhZk/afMgfqmGOnpWewgALakZmFjdGlvbngdY29tLmFudGhyb3BpYy5jbGF1ZGUucHJvdmlkZWRqcGFyYW1ldGVyc6F4H2NvbS5hbnRocm9waWMub3JpZ2luLWNvbmZpZGVuY2VndW5rbm93bmtkZXNjcmlwdGlvbnhmQ2xhdWRlIHByb3ZpZGVkIHRoaXMgZmlsZSBhdCB0aGUgcmVxdWVzdCBvZiBhIHVzZXIgYW5kIG1heSBoYXZlIGNyZWF0ZWQgb3IgbW9kaWZpZWQgdGhlIGZpbGUgY29udGVudHMubXNvZnR3YXJlQWdlbnShZG5hbWVmQ2xhdWRlcmFsbEFjdGlvbnNJbmNsdWRlZPUAAADIanVtYgAAAEBqdW1kY2JvcgARABCAAACqADibcRNjMnBhLmhhc2guZGF0YQAAAAAYYzJzaGxsa+N6L06B4h+3K5XV+AcAAACAY2JvcqVjYWxnZnNoYTI1NmNwYWRMAAAAAAAAAAAAAAAAZGhhc2hYIPEuqxUXD15aRtsQaSUdYY81wmvuRoa8AQHyfU/7N2bJZG5hbWVuanVtYmYgbWFuaWZlc3RqZXhjbHVzaW9uc4GiZXN0YXJ0GShwZmxlbmd0aBkeBAAAAj5qdW1iAAAAJ2p1bWRjMmNsABEAEIAAAKoAOJtxA2MycGEuY2xhaW0udjIAAAACD2Nib3KlY2FsZ2ZzaGEyNTZpc2lnbmF0dXJleE1zZWxmI2p1bWJmPS9jMnBhL3VybjpjMnBhOjU4NDIwNzMyLTc1OGUtNDljNS04NWFhLWMwZmVkNmU0MjExYi9jMnBhLnNpZ25hdHVyZWppbnN0YW5jZUlEeCx4bXA6aWlkOmVhYTZhOGViLWY0OTktNGUxOC1iYjYyLWNhODRkNGNlMTkxN3JjcmVhdGVkX2Fzc2VydGlvbnODomN1cmx4LXNlbGYjanVtYmY9YzJwYS5hc3NlcnRpb25zL2MycGEuaW5ncmVkaWVudC52M2RoYXNoWCBMN72dXhxdQ21B+oxAV9A2FmT9p8yB+qYY6elZ7CAAtqJjdXJseCpzZWxmI2p1bWJmPWMycGEuYXNzZXJ0aW9ucy9jMnBhLmFjdGlvbnMudjJkaGFzaFgghOAIIcYpU/RqHdak5vvtlxHawhxd/v2i4oZpcEHMGyGiY3VybHgpc2VsZiNqdW1iZj1jMnBhLmFzc2VydGlvbnMvYzJwYS5oYXNoLmRhdGFkaGFzaFggnXCc/8fh1y36sAmPl6btumPE7mroWY9UFaHAidSo+/R0Y2xhaW1fZ2VuZXJhdG9yX2luZm+jZG5hbWVvQW50aHJvcGljIEZpbGVzZ3ZlcnNpb25lMS4wLjBrc3BlY1ZlcnNpb25lMi40LjAAABA4anVtYgAAAChqdW1kYzJjcwARABCAAACqADibcQNjMnBhLnNpZ25hdHVyZQAAABAIY2JvctKEWQISogEmGCFZAgowggIGMIIBjaADAgECAhRA5aAK7sI50L64g/oGQgU9Z1UTADAKBggqhkjOPQQDAzBJMRcwFQYDVQQKEw5BbnRocm9waWMsIFBCQzEuMCwGA1UEAxMlQW50aHJvcGljIENvbnRlbnQgQ3JlZGVudGlhbHMgUm9vdCBDQTAeFw0yNjA4MDcxODQzNTZaFw0yODA4MDYxOTQzNTZaMEQxFzAVBgNVBAoTDkFudGhyb3BpYywgUEJDMSkwJwYDVQQDEyBBbnRocm9waWMgQ2xhdWRlIENvbnRlbnQgU2lnbmluZzBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABJh6CmvLUBgFFNU0vUKlOVtE6djd17L5SuwX0LemFisBM3dkd/3cyjxFA3Qo5S46fX0/ihY0VZ7mfb9KF703t5OjWDBWMA4GA1UdDwEB/wQEAwIHgDAVBgNVHSUEDjAMBgorBgEEAYPoXgIBMAwGA1UdEwEB/wQCMAAwHwYDVR0jBBgwFoAUzlHiBIFOZFsj+OPEz5o+nMHXXMIwCgYIKoZIzj0EAwMDZwAwZAIwMXMdFJ4BetLLVY7ORuE9noqbbAZOZn/aArXyTwFAZfKrPzxF2vPoJNf1+UCdg1XGAjBwX1zd9WGqYkqmL5SFqw1QySjr1zJfpJM9+1rdDwSPLMOPOjKuiXjoU/pUUeG9RwmhY3BhZFkNngAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPZYQDDRvjqrggxY4hfvTU5AJTCxqMP1rRkKFI94x4tOgYcexE1yjP4oDVDaEvrgMK86cwgyYgNFMme8h28zYGO20LQ=</c2pa:manifest></metadata></svg>

| Repair | What changes | Cost |
|---|---|---|
| Recalibrate | only the width of the forecast interval | almost none |
| Fine-tune | the last layers of the network | small |
| Retrain | everything: a new network | large |

The two tests ask: *are the errors at most 10% worse than those of a simple linear regression?* and *does the interval contain the truth often enough?* A repair needs evidence for both. "No problem found" is not enough, because with little data one never finds a problem.

If both tests are valid at level α/2, a bad cheap repair is used with probability at most α per alarm. The short proof, and why its assumption fails in practice, is in [docs/THEORY.md](docs/THEORY.md).

### Words used below

| Term | Meaning |
|---|---|
| Coverage | how often the truth falls inside the interval; the target is 90% |
| Interval score | one number for interval quality: width plus a penalty for misses; lower is better |
| GARCH noise | random shocks where calm and wild periods alternate |
| iid / block | bootstrap versions that ignore / try to respect dependence over time |
| Adaptive conformal | a competitor that adjusts the interval width after every step |

## Main results

![Interval score of all policies in the simulations](results/figures/sim_interval_score.png)

*Simulated data, lower is better. S0: no change. S1, S2: noise level changes. S3 to S6: the pattern itself changes.*

**The tests alone** (400 observations, candidate exactly at the edge, nominal 5%, Monte Carlo standard error at most 0.7 points):

| Test | independent, iid | independent, block | GARCH, iid | GARCH, block |
|---|---|---|---|---|
| Coverage | 3.5%<!--level/percentile/coverage/0.85/independent/400/iid/1/rate\|pct--> | 6.0%<!--level/percentile/coverage/0.85/independent/400/block/1/rate\|pct--> | 26.1%<!--level/percentile/coverage/0.85/garch/400/iid/1/rate\|pct--> | 23.1%<!--level/percentile/coverage/0.85/garch/400/block/1/rate\|pct--> |
| Error (slope too low) | 5.2%<!--level/percentile/error_low/1.1/independent/400/iid/1/rate\|pct--> | 6.0%<!--level/percentile/error_low/1.1/independent/400/block/1/rate\|pct--> | 18.8%<!--level/percentile/error_low/1.1/garch/400/iid/1/rate\|pct--> | 16.3%<!--level/percentile/error_low/1.1/garch/400/block/1/rate\|pct--> |

**The full loop** (10 settings, 500 series each, standard errors in brackets):

- An inadequate cheap model was deployed at 0.5%<!--overall/all alarms/gaussian/nexus_block/inadequate_deployed|pct--> (0.1<!--overall/all alarms/gaussian/nexus_block/inadequate_deployed_se|pct-->) of the alarms with Gaussian noise and 3.6%<!--overall/all alarms/garch/nexus_block/inadequate_deployed|pct--> (0.4<!--overall/all alarms/garch/nexus_block/inadequate_deployed_se|pct-->) with GARCH noise. In the hardest setting it was 8.2%<!--quality/alarm after change/S1/garch/nexus_block/inadequate_deployed|pct--> (1.2<!--quality/alarm after change/S1/garch/nexus_block/inadequate_deployed_se|pct-->).
- NEXUS had the best interval score in **none** of the ten settings. Adaptive conformal inference wins when only the variance changes (Gaussian noise). Always retraining on post-alarm data beats NEXUS in every setting with a change; with a rolling training window the picture is mixed.
- NEXUS used 17%<!--paired/S2/gaussian/cost/retrain/ratio|pct--> to 84%<!--paired/S4/gaussian/cost/retrain/ratio|pct--> of the training cost of always retraining (Gaussian noise).

**S&P 500 volatility, 2019 to 2026** (2,009<!--stock/2019 onwards/never/days--> days, settings frozen before the run, 95% block bootstrap intervals):

| Policy | Interval score (lower is better) | Coverage | Cost (thousand sample-steps) |
|---|---|---|---|
| Always retrain | 3.62<!--stock/2019 onwards/retrain/interval_score--> [3.47<!--stock/2019 onwards/retrain/interval_score_low-->, 3.78<!--stock/2019 onwards/retrain/interval_score_high-->] | 90.4%<!--stock/2019 onwards/retrain/coverage\|pct--> | 973<!--stockevents/2019 onwards/retrain/cost\|k--> |
| Retrain every year | 3.65<!--stock/2019 onwards/schedule/interval_score--> [3.49<!--stock/2019 onwards/schedule/interval_score_low-->, 3.81<!--stock/2019 onwards/schedule/interval_score_high-->] | 89.9%<!--stock/2019 onwards/schedule/coverage\|pct--> | 2,482<!--stockevents/2019 onwards/schedule/cost\|k--> |
| NEXUS (block) | 3.75<!--stock/2019 onwards/nexus_block/interval_score--> [3.62<!--stock/2019 onwards/nexus_block/interval_score_low-->, 3.89<!--stock/2019 onwards/nexus_block/interval_score_high-->] | 94.0%<!--stock/2019 onwards/nexus_block/coverage\|pct--> | 220<!--stockevents/2019 onwards/nexus_block/cost\|k--> |
| Adaptive conformal | 3.75<!--stock/2019 onwards/aci/interval_score--> [3.57<!--stock/2019 onwards/aci/interval_score_low-->, 3.94<!--stock/2019 onwards/aci/interval_score_high-->] | 90.0%<!--stock/2019 onwards/aci/coverage\|pct--> | 0 |
| Never update | 3.86<!--stock/2019 onwards/never/interval_score--> [3.62<!--stock/2019 onwards/never/interval_score_low-->, 4.10<!--stock/2019 onwards/never/interval_score_high-->] | 83.5%<!--stock/2019 onwards/never/coverage\|pct--> | 0 |

Always retraining is significantly better than NEXUS (Diebold-Mariano p = 0.0001<!--dm/2019 onwards/retrain/interval score/p-->). NEXUS and adaptive conformal inference cannot be distinguished (p = 0.98<!--dm/2019 onwards/aci/interval score/p-->). The years 2007 to 2018 had been seen in an earlier version and are reported separately in the paper. This is a study of model updating, not a trading strategy.

## Start here

You need Python 3.12. On macOS or Linux (Windows: see the guide):

```bash
git clone <address of this repository>
cd <folder name>
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python experiments/example_run.py
```

The first command after the installation runs all checks, the second shows one alarm and its decision step by step. Together they take about a minute. All results are saved in `results/`, so tables and figures can be rebuilt without running the long studies again.

- [GUIDE.md](GUIDE.md): how to run everything, with runtimes
- [MANUAL.md](MANUAL.md): what every file does, and where to change things
- [docs/paper/paper.pdf](docs/paper/paper.pdf): paper draft
- [docs/THEORY.md](docs/THEORY.md): proof and the effect of dependence
- [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md): findings and weak points

## What is where

| Folder | Contents |
|---|---|
| `nexus/` | the method: network, intervals, monitoring, tests, controller, competitors |
| `experiments/`, `configs/` | scripts and settings of every study |
| `results/` | saved results, tables and figures |
| `tests/` | automatic checks, including that no decision uses future data |
| `docs/` | theory, notes, report, paper |
| `nexus_stock/` | the first version, kept as a record |

## Limitations

- After an alarm on stock data NEXUS waits 185 trading days before it decides, and a second change in that time can mislead it.
- After a false alarm it is busy collecting data and can miss a real change for a long time.
- The networks are small, and the simulations cover one change per series and one type of volatility clustering.
- This is research code.

## Credit

Choosing the simplest adequate model update is not a new idea. It follows Vergouwe et al. (2017), [doi:10.1002/sim.7179](https://doi.org/10.1002/sim.7179), and Davis et al. (2019), [doi:10.1093/jamia/ocz127](https://doi.org/10.1093/jamia/ocz127), who developed such procedures for clinical prediction models. Adaptive conformal inference is by [Gibbs and Candès (2021)](https://arxiv.org/abs/2106.00170). What is studied here is the combination with monitoring and non-inferiority tests on error and coverage, and how these tests behave under time dependence.

## Licence

[MIT](LICENSE)
