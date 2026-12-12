"""Generate realistic multi-page sample solar PDFs for testing and demos.

Uses only the Python standard library (no extra PDF writer dependencies) so
anyone cloning the repository can create deterministic test PDFs immediately.
"""

from pathlib import Path


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_multipage_pdf(pages: list[list[str]]) -> bytes:
    """Create a valid PDF 1.4 binary from a list of pages (each a list of lines)."""
    objects: list[bytes] = [b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"]
    page_refs: list[str] = []
    page_and_content_objs: list[bytes] = []
    next_id = 4

    for lines in pages:
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_refs.append(f"{page_id} 0 R")

        commands = ["BT", "/F1 11 Tf", "50 750 Td", "15 TL"]
        for idx, line in enumerate(lines):
            escaped = _escape_pdf_text(line)
            if idx == 0:
                commands.append(f"({escaped}) Tj")
            else:
                commands.append(f"T* ({escaped}) Tj")
        commands.append("ET")
        stream_bytes = "\n".join(commands).encode("latin1")

        page_and_content_objs.append(
            (
                f"{page_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
                f"endobj\n"
            ).encode("latin1")
        )
        page_and_content_objs.append(
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )

    kids = " ".join(page_refs)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>\nendobj\n".encode("latin1")
    )
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    objects.extend(page_and_content_objs)

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin1"))
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("latin1"))

    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode(
            "latin1"
        )
    )
    return bytes(pdf)


SAMPLE_DOCUMENTS: dict[str, list[list[str]]] = {
    "SunPeak_450W_Solar_Panel_Manual.pdf": [
        [
            "SUNPEAK SP-450M MONOCRYSTALLINE SOLAR MODULE - TECHNICAL MANUAL",
            "Section 1: Electrical Characteristics at STC (1000 W/m2, 25 C, AM1.5)",
            "Maximum Power (Pmax): 450 Wp (+/- 3 percent power tolerance).",
            "Open-Circuit Voltage (Voc): 49.5 V.",
            "Short-Circuit Current (Isc): 11.45 A.",
            "Maximum Power Voltage (Vmp): 41.4 V.",
            "Maximum Power Current (Imp): 10.87 A.",
            "Module Efficiency: 22.1 percent.",
            "Maximum System Voltage: 1500 V DC (IEC / UL).",
            "Maximum Series Fuse Rating: 20 A.",
            "Temperature Coefficient of Pmax: -0.34 percent per degree C.",
            "Temperature Coefficient of Voc: -0.26 percent per degree C.",
        ],
        [
            "Section 2: Mechanical Installation and Mounting Clearances",
            "Module Dimensions: 1908 mm x 1134 mm x 30 mm. Weight: 23.5 kg.",
            "Frame Material: Anodized aluminum alloy with IP68 rated junction box.",
            "Minimum Roof Clearance: Maintain at least 100 mm air gap below module frame",
            "for passive airflow cooling and fire-class rating compliance.",
            "Mounting Clamps: Use M8 stainless steel bolts torqued to 16 to 20 N-m.",
            "Do not drill extra holes in the anodized frame; doing so voids the warranty.",
            "Snow and Wind Load Rating: 5400 Pa front static load, 2400 Pa rear wind load.",
            "Electrical Grounding: Connect equipment grounding conductor (minimum 6 AWG)",
            "to the designated grounding hole marked with the earth symbol on the frame.",
            "MC4 Connectors: Ensure mating connectors click firmly and are never disconnected",
            "under DC load. Maintain a minimum cable bend radius of 40 mm.",
        ],
        [
            "Section 3: Product and Linear Power Output Warranty",
            "Product Workmanship Warranty: 12 years against defects in materials and assembly.",
            "Linear Power Output Warranty: 25 years from original installation date.",
            "First-year degradation shall not exceed 2.0 percent of nameplate Pmax.",
            "Annual degradation from Year 2 through Year 25 shall not exceed 0.45 percent/year.",
            "Guaranteed output at Year 25 is at least 87.2 percent of nominal rated power.",
            "Warranty claims require module serial number, proof of purchase, and flash-test log.",
        ],
    ],
    "VoltGrid_10kW_Hybrid_Inverter_Manual.pdf": [
        [
            "VOLTGRID VG-10K HYBRID SOLAR INVERTER - INSTALLATION & SPEC SHEET",
            "Section 1: DC PV Input and AC Output Specifications",
            "Rated AC Output Power: 10,000 W continuous; Peak Backup Surge: 15,000 VA (10 sec).",
            "MPPT Operating Voltage Range: 150 V to 850 V DC.",
            "Maximum PV Input Voltage: 1000 V DC (do not exceed even in cold temperatures).",
            "Number of Independent MPPT Trackers: 2 MPPTs, 2 strings per MPPT.",
            "Maximum Usable Input Current per MPPT: 26 A (Short-circuit limit: 32 A).",
            "Maximum Conversion Efficiency: 98.4 percent; European Efficiency: 97.6 percent.",
            "Grid Output Voltage: 230/400 V AC three-phase or 240 V split-phase depending on SKU.",
        ],
        [
            "Section 2: Installation Guidelines, Clearances, and Rapid Shutdown",
            "Mounting Location: Install vertically on a non-combustible wall out of direct sun.",
            "Enclosure Rating: IP65 weatherproof for indoor or shaded outdoor installation.",
            "Required Clearances: 300 mm top, 300 mm bottom, 200 mm left and right.",
            "Operating Ambient Temperature: -25 C to +60 C (derating occurs above 45 C).",
            "Rapid Shutdown Compliance: Integrated SunSpec-compatible transmitter reduces array",
            "conductors outside the array boundary to below 30 V within 30 seconds of initiation.",
            "Surge Protection: Built-in Type II DC and AC SPDs; external lightning arrestor",
            "recommended in high-lightning regions.",
        ],
        [
            "Section 3: Fault Codes and Preventive Maintenance",
            "Fault Code E01 (Grid Overvoltage): AC grid voltage exceeded 264 V; verify utility tap.",
            "Fault Code E04 (Isolation Resistance Low): PV string ground-fault detected (< 100 kOhm).",
            "Inspect DC home-run conduit and MC4 connectors for moisture ingress before restarting.",
            "Fault Code E09 (Battery BMS Comm Loss): Check RS485/CAN termination resistor (120 Ohm).",
            "Maintenance Schedule: Inspect cooling fans and clean heatsink fins every 6 months.",
            "Standard Inverter Warranty: 10 years parts and factory repair coverage.",
        ],
    ],
    "LFP_15kWh_Battery_Warranty_and_Safety.pdf": [
        [
            "POWERCELL LFP-15KWH LITHIUM IRON PHOSPHATE BATTERY - SAFETY & SPECS",
            "Section 1: Battery Chemistry and Electrical Parameters",
            "Chemistry: Lithium Iron Phosphate (LiFePO4 / LFP), cobalt-free thermal stability.",
            "Usable Energy Capacity: 14.3 kWh (Nominal Total Energy: 15.0 kWh).",
            "Nominal DC Voltage: 51.2 V (Operating Range: 44.8 V to 57.6 V).",
            "Maximum Continuous Charge/Discharge Current: 150 A (7.68 kW continuous).",
            "Recommended Depth of Discharge (DoD): 95 percent.",
            "Cycle Life Rating: 6,000 cycles at 90 percent DoD and 25 C to 80 percent State of Health.",
            "Ingress Protection: IP65 floor-standing or wall-mounted cabinet.",
        ],
        [
            "Section 2: Operating Conditions and 10-Year Warranty Terms",
            "Charge Temperature Range: 0 C to +50 C (BMS blocks charging below 0 C to prevent plating).",
            "Discharge Temperature Range: -10 C to +55 C.",
            "Storage Requirement: Store at 40 to 60 percent State of Charge and recharge every 6 months.",
            "Warranty Coverage: 10 years OR 45 MWh total energy throughput, whichever comes first.",
            "End-of-Warranty Capacity Guarantee: Minimum 70 percent retained usable capacity at Year 10.",
            "Fire Safety Clearance: Maintain at least 500 mm from combustible materials and exits.",
        ],
    ],
}


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "sample_docs"
    output_dir.mkdir(parents=True, exist_ok=True)

    for filename, pages in SAMPLE_DOCUMENTS.items():
        pdf_bytes = build_multipage_pdf(pages)
        dest = output_dir / filename
        dest.write_bytes(pdf_bytes)
        print(f"Generated {dest} ({len(pdf_bytes)} bytes, {len(pages)} pages)")


if __name__ == "__main__":
    main()
