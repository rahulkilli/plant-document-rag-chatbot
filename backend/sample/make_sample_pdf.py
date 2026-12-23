"""
Generates the demo document: backend/sample/sample_manual.pdf (not committed;
the app runs this automatically when the PDF is missing)

A FICTIONAL operations & maintenance manual for a made-up water treatment
plant pump station. Every name, number and procedure in it is invented for
demonstration purposes; it is not engineering guidance for real equipment.

The live demo loads this document at startup, so visitors can start asking
questions immediately without uploading anything. Regenerate with:

    python backend/sample/make_sample_pdf.py
"""
import os

import pymupdf

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_manual.pdf")

CSS = """
body { font-family: sans-serif; font-size: 10.5pt; line-height: 1.35; }
h1 { font-size: 20pt; color: #0b4f6c; margin-bottom: 4pt; }
h2 { font-size: 14pt; color: #0b4f6c; margin-top: 14pt; }
h3 { font-size: 11.5pt; margin-top: 10pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0; }
th, td { border: 1px solid #555; padding: 3pt 5pt; font-size: 9.5pt; text-align: left; }
th { background-color: #dbe9f0; }
.note { border: 1px solid #c77d00; background-color: #fff4e0; padding: 5pt; }
.small { font-size: 8.5pt; color: #555; }
"""

HTML = """
<h1>Northfield Water Treatment Plant</h1>
<h2>High-Lift Pump Station HL-2 &mdash; Operations &amp; Maintenance Manual</h2>
<p class="small">Document No. NWTP-OM-HL2-004 &middot; Revision C &middot; Issued March 2025 &middot;
Prepared by the Northfield Plant Engineering Group. FICTIONAL SAMPLE DOCUMENT created for
demonstrating a document Q&amp;A chatbot; all names and values are invented.</p>

<h2>1. Purpose and Scope</h2>
<p>This manual covers the operation, routine maintenance and troubleshooting of High-Lift Pump
Station HL-2, which delivers treated water from the clearwell to the Northfield distribution
network. It applies to plant operators, maintenance technicians and contractors working on
HL-2 equipment. The station runs continuously and supplies an average of 38 million litres
per day (MLD), with a peak design capacity of 55 MLD.</p>

<h2>2. Station Overview</h2>
<p>HL-2 contains three identical horizontal split-case centrifugal pumps, designated P-201,
P-202 and P-203. Normal operation is two duty pumps and one standby pump. The duty and standby
roles rotate every Monday at 08:00 so that run hours stay balanced across all three units.
Each pump is driven by a 315 kW, 6.6 kV induction motor through a flexible disc coupling.
Pumps P-201 and P-202 are fitted with variable frequency drives (VFDs); P-203 is a
fixed-speed unit started by a soft starter.</p>
<p>Discharge pressure is controlled by the plant SCADA system, which adjusts VFD speed to hold
a header pressure setpoint of 5.2 bar. Each pump discharge has a non-slam check valve and a
motorised butterfly isolation valve (MOV-201, MOV-202 and MOV-203).</p>

<h3>2.1 Equipment Specifications</h3>
<table>
<tr><th>Parameter</th><th>Value</th></tr>
<tr><td>Pump type</td><td>Horizontal split-case, double suction centrifugal</td></tr>
<tr><td>Rated flow (each pump)</td><td>1,150 m&sup3;/h</td></tr>
<tr><td>Rated head</td><td>68 m</td></tr>
<tr><td>Rated speed</td><td>1,480 rpm</td></tr>
<tr><td>Best efficiency point (BEP) efficiency</td><td>86%</td></tr>
<tr><td>Motor rating</td><td>315 kW, 6.6 kV, 3-phase, 50 Hz</td></tr>
<tr><td>Bearing type</td><td>Grease-lubricated rolling element bearings</td></tr>
<tr><td>Shaft seal</td><td>Cartridge mechanical seal with Plan 11 flush</td></tr>
<tr><td>Minimum continuous flow</td><td>350 m&sup3;/h</td></tr>
<tr><td>Maximum allowable working pressure</td><td>16 bar</td></tr>
</table>

<h2>3. Normal Operation</h2>
<h3>3.1 Pre-Start Checks</h3>
<p>Before starting any pump that has been out of service for more than 24 hours, the operator
shall confirm that the suction valve is fully open, the casing is primed and vented, the
mechanical seal flush line is open, the coupling guard is installed, and no maintenance permit
is open against the pump. The motor space heater must have been energised for at least
12 hours if the motor has been idle in humid conditions.</p>
<h3>3.2 Starting a Pump</h3>
<p>1. Select the pump in SCADA and confirm it is in REMOTE mode.<br/>
2. Confirm the discharge valve is closed; the pump must always be started against a closed
discharge valve to limit starting current.<br/>
3. Issue the START command. The VFD ramps to minimum speed (60% / 888 rpm) over 20 seconds.<br/>
4. The discharge MOV opens automatically once discharge pressure exceeds 3.0 bar.<br/>
5. Verify vibration is below 4.5 mm/s and bearing temperatures are stable within 30 minutes.</p>
<h3>3.3 Stopping a Pump</h3>
<p>Close the discharge MOV first, then stop the pump once the valve reports fully closed. This
sequence prevents water hammer in the 900 mm discharge header. Never stop a pump by opening its
motor breaker except in an emergency.</p>

<h2>4. Alarms and Protection Setpoints</h2>
<table>
<tr><th>Signal</th><th>Alarm (warning)</th><th>Trip (shutdown)</th></tr>
<tr><td>Drive-end bearing temperature</td><td>85 &deg;C</td><td>95 &deg;C</td></tr>
<tr><td>Non-drive-end bearing temperature</td><td>85 &deg;C</td><td>95 &deg;C</td></tr>
<tr><td>Motor winding temperature</td><td>130 &deg;C</td><td>145 &deg;C</td></tr>
<tr><td>Pump vibration (velocity, RMS)</td><td>7.1 mm/s</td><td>11.0 mm/s</td></tr>
<tr><td>Suction pressure (low)</td><td>0.4 bar</td><td>0.2 bar</td></tr>
<tr><td>Discharge header pressure (high)</td><td>7.5 bar</td><td>8.5 bar</td></tr>
<tr><td>Clearwell level (low)</td><td>2.0 m</td><td>1.2 m</td></tr>
</table>
<p>A trip on any pump automatically starts the standby pump after a 10-second delay, provided the
standby pump is in REMOTE mode and has no active trips.</p>

<h2>5. Preventive Maintenance Schedule</h2>
<table>
<tr><th>Task</th><th>Interval</th><th>Responsible</th></tr>
<tr><td>Visual inspection, leak check, seal flush flow check</td><td>Daily</td><td>Operator</td></tr>
<tr><td>Record vibration and bearing temperatures</td><td>Weekly</td><td>Operator</td></tr>
<tr><td>Grease pump bearings (NLGI 2 lithium complex, 25 g per bearing)</td><td>Every 2,000 run hours</td><td>Mechanical technician</td></tr>
<tr><td>Grease motor bearings (polyurea grease, 40 g per bearing)</td><td>Every 4,000 run hours</td><td>Electrical technician</td></tr>
<tr><td>Coupling alignment check (laser)</td><td>Every 6 months</td><td>Mechanical technician</td></tr>
<tr><td>Motor insulation resistance test (minimum 100 M&Omega; at 5 kV)</td><td>Annually</td><td>Electrical technician</td></tr>
<tr><td>Replace mechanical seal cartridge</td><td>Every 24,000 run hours or on leakage</td><td>Mechanical technician</td></tr>
<tr><td>Pump performance test against curve</td><td>Every 2 years</td><td>Plant engineer</td></tr>
</table>
<div class="note"><b>Note:</b> Over-greasing is a common cause of high bearing temperature.
Apply only the quantities listed above and run the pump for 30 minutes afterwards to confirm the
temperature settles.</div>

<h2>6. Safety and Isolation</h2>
<p>All work on HL-2 pumps requires a permit to work and lockout/tagout (LOTO). To isolate a pump:
lock the motor breaker open at switchboard SWB-6.6-02, lock the VFD isolator, close and lock the
suction and discharge valves, and drain the casing through drain valve DV-2x1 (where x is the pump
number). Verify zero energy by attempting a local start before beginning work. The maximum
discharge header pressure that may be present behind a closed isolation valve is 8.5 bar.</p>
<p>Personal protective equipment for work in the pump hall: safety boots, hearing protection
(noise exceeds 88 dBA with two pumps running), safety glasses and gloves. Arc-flash rated PPE
(category 2) is required for any work inside the 6.6 kV switchboard.</p>

<h2>7. Troubleshooting Guide</h2>
<table>
<tr><th>Symptom</th><th>Likely cause</th><th>Corrective action</th></tr>
<tr><td>Low discharge pressure with normal speed</td><td>Worn wear rings, air in casing, or partially closed suction valve</td><td>Vent casing, confirm suction valve open, schedule performance test</td></tr>
<tr><td>High vibration</td><td>Misalignment, cavitation, or loose foundation bolts</td><td>Check alignment, check suction pressure, torque foundation bolts to 280 N&middot;m</td></tr>
<tr><td>High bearing temperature</td><td>Over-greasing, under-greasing, or contaminated grease</td><td>Check last greasing record, purge and regrease to schedule quantity</td></tr>
<tr><td>Mechanical seal leakage above 10 drops/minute</td><td>Worn seal faces or blocked flush line</td><td>Clear flush line; if leakage continues, replace seal cartridge</td></tr>
<tr><td>Pump fails to start from SCADA</td><td>Pump in LOCAL mode, active trip, or open permit</td><td>Check mode selector, reset trips, confirm no open permit</td></tr>
<tr><td>Noise like gravel inside pump</td><td>Cavitation from low suction pressure</td><td>Check clearwell level and suction strainer; reduce flow</td></tr>
</table>

<h2>8. Contacts and Revision History</h2>
<p>Questions about this manual should be directed to the Plant Engineering Group, extension 4410.
Out-of-hours mechanical or electrical emergencies are handled by the on-call maintenance
supervisor through the control room.</p>
<table>
<tr><th>Revision</th><th>Date</th><th>Description</th></tr>
<tr><td>A</td><td>June 2022</td><td>Initial issue</td></tr>
<tr><td>B</td><td>February 2024</td><td>VFDs added to P-201 and P-202; setpoints updated</td></tr>
<tr><td>C</td><td>March 2025</td><td>Greasing intervals revised; troubleshooting guide expanded</td></tr>
</table>
"""


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    story = pymupdf.Story(html=HTML, user_css=CSS)
    writer = pymupdf.DocumentWriter(OUT)
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (50, 50, -50, -50)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    with pymupdf.open(OUT) as doc:
        doc.set_metadata({"title": "HL-2 Pump Station O&M Manual (fictional sample)",
                          "author": "Northfield Plant Engineering Group (fictional)"})
        doc.saveIncr()
        print(f"Wrote {OUT} ({doc.page_count} pages)")


if __name__ == "__main__":
    main()
