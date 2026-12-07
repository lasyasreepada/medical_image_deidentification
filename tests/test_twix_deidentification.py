"""Tests for the TWIX anonymizer.

Built around synthetic TWIX files, so these run without any real patient data.
Every name, MRN, date and serial below is invented.

The central invariant is that the anonymized header is the SAME LENGTH as the
original. A TWIX header carries byte offsets to the measurement data, so a
replacement that changes the length shifts everything after it and the file
stops being readable.
"""

import os
import shutil
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mede.twix_deidentification import TwixAnonymizer, anonymize_twix  # noqa: E402

SERIAL = "45306"
NAME = "ALPHA^ANNE^B^^"
MRN = "23147655"
DOB = "19800813"
FRAME_UID = f"1.3.12.2.1107.5.2.19.{SERIAL}.1.20231013075617939.0.0.0"
REF_UID = f"1.3.12.2.1107.5.2.19.{SERIAL}.1.20231013075601234.0.0.1"


def header(age="37.000000", extra="", omit=()):
    """An XProtocol-shaped header. `omit` drops fields, to test missing ones."""
    lines = {
        "PatientName": f'<ParamString."tPatientName">  {{ "{NAME}"  }}\n',
        "PatientID": f'<ParamString."PatientID">  {{ "{MRN}"  }}\n',
        "PatientBirthDay": f'<ParamString."PatientBirthDay">  {{ "{DOB}"  }}\n',
        "PatientSex": '<ParamLong."lPatientSex">  { 2  }\n',
        "PatientAge": f'<ParamDouble."flPatientAge">  {{ <Precision> 6  {age}  }}\n',
        "PatientWeight": '<ParamDouble."flUsedPatientWeight">  { <Precision> 6  81.647003  }\n',
        "DeviceSerialNumber": f'<ParamString."DeviceSerialNumber">  {{ "{SERIAL}"  }}\n',
        "FrameOfReference": f'<ParamString."FrameOfReference">  {{ "{FRAME_UID}"  }}\n',
        "tReferenceImage0": f'<ParamString."tReferenceImage0">  {{ "{REF_UID}"  }}\n',
        "tProtocolName": '<ParamString."tProtocolName">  { "svs_se_97_ALPHA"  }\n',
        "InstitutionName": '<ParamString."InstitutionName">  { "Some Hospital"  }\n',
        "InstitutionAddress": '<ParamString."InstitutionAddress">  { "1 Road, Town 02115"  }\n',
        "TR": '<ParamDouble."TR">  { <Precision> 6  1700.000000  }\n',
    }
    body = "".join(v for k, v in lines.items() if k not in omit)
    return "### ASCCONV BEGIN ###\n" + body + extra + "### ASCCONV END ###\n"


def build_vb_file(path, header_string):
    """Minimal VB-format TWIX: uint32 header size, header, 24 trailing bytes, data."""
    payload = header_string.encode("latin-1")
    trailer = b"\x00" * 24
    header_size = 4 + len(payload) + len(trailer)
    with open(path, "wb") as f:
        f.write(struct.pack("I", header_size))
        f.write(payload)
        f.write(trailer)
        f.write(b"\xde\xad\xbe\xef" * 64)
    return header_size


def build_vd_file(path, n_measurements=2, protocol_name="svs_se_97_ALPHA"):
    """Multi-measurement VD/VE-format TWIX.

    Layout: uint32 0, uint32 n, then one 152-byte MrParcRaidFileEntry per
    measurement (IIQQ64s64s), then each measurement's header and data at the
    offset its entry points to.
    """
    entries_end = 8 + 152 * n_measurements
    blobs, entries, cursor = [], [], entries_end
    for i in range(n_measurements):
        payload = header(extra=f'<ParamLong."MeasIndex">  {{ {i}  }}\n').encode("latin-1")
        trailer = b"\x00" * 24
        header_size = 4 + len(payload) + len(trailer)
        data = b"\x01\x02\x03\x04" * 32
        blob = struct.pack("I", header_size) + payload + trailer + data
        entries.append(
            struct.pack(
                "IIQQ64s64s",
                i + 1,
                1,
                cursor,
                len(blob),
                NAME.encode("latin-1").ljust(64, b"\x00"),
                protocol_name.encode("latin-1").ljust(64, b"\x00"),
            )
        )
        blobs.append(blob)
        cursor += len(blob)

    with open(path, "wb") as f:
        f.write(struct.pack("II", 0, n_measurements))
        for e in entries:
            f.write(e)
        for b in blobs:
            f.write(b)


def read_raid_entries(path):
    """[(patient_name, protocol_name)] decoded from a VD file's RAID entries."""
    with open(path, "rb") as f:
        _, n = struct.unpack("II", f.read(8))
        out = []
        for i in range(n):
            f.seek(8 + 152 * i)
            fields = struct.unpack("IIQQ64s64s", f.read(152))
            out.append(
                (
                    fields[4].decode("latin-1").rstrip("\x00"),
                    fields[5].decode("latin-1").rstrip("\x00"),
                )
            )
    return out


class TestLengthPreserved(unittest.TestCase):
    """The one invariant that cannot be broken."""

    def test_header_length_unchanged(self):
        original = header()
        out, _ = TwixAnonymizer.anonymize_twix_header(original)
        self.assertEqual(len(out), len(original))

    def test_file_size_unchanged_end_to_end(self):
        tmp = tempfile.mkdtemp()
        try:
            src = os.path.join(tmp, "in.dat")
            build_vb_file(src, header())
            before = os.path.getsize(src)
            with open(src, "rb") as fin, open(
                os.path.join(tmp, "out.dat"), "wb"
            ) as fout:
                TwixAnonymizer.anonymize_twix_vb(fin, fout)
            self.assertEqual(before, os.path.getsize(os.path.join(tmp, "out.dat")))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestMissingFieldsDoNotCrash(unittest.TestCase):
    """Every one of these raised before: the guards were missing."""

    def test_no_institution_address(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(
            header(omit=("InstitutionAddress",))
        )
        self.assertNotIn(MRN, out)

    def test_no_frame_of_reference(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(
            header(omit=("FrameOfReference",))
        )
        self.assertNotIn(MRN, out)

    def test_no_patient_name(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(header(omit=("PatientName",)))
        self.assertNotIn(MRN, out)

    def test_short_uid_does_not_index_error(self):
        """'.split(".")[10]' on a UID with fewer components raised IndexError."""
        short = header(omit=("FrameOfReference",))
        short += '<ParamString."FrameOfReference">  { "1.2.3"  }\n'
        out, _ = TwixAnonymizer.anonymize_twix_header(short)
        self.assertNotIn(MRN, out)

    def test_almost_empty_header(self):
        out, _ = TwixAnonymizer.anonymize_twix_header("### ASCCONV BEGIN ###\n")
        self.assertEqual(out, "### ASCCONV BEGIN ###\n")


class TestRaidEntry(unittest.TestCase):
    """The 64-byte name fields in a VD RAID entry, outside the XProtocol header."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.src = os.path.join(self.tmp, "scan.dat")
        self.out = os.path.join(self.tmp, "out")
        os.makedirs(self.out)
        build_vd_file(self.src, n_measurements=2)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_protocol_name_is_swept(self):
        """Used to be written through untouched, keeping a typed-in name."""
        self.assertEqual(read_raid_entries(self.src)[0][1], "svs_se_97_ALPHA")

        anonymize_twix(self.src, self.out)
        for _, protocol in read_raid_entries(os.path.join(self.out, "scan.dat")):
            self.assertNotIn("ALPHA", protocol)
            self.assertIn("svs_se_97", protocol)

    def test_patient_name_field_cleared(self):
        anonymize_twix(self.src, self.out)
        for patient, _ in read_raid_entries(os.path.join(self.out, "scan.dat")):
            self.assertNotIn("ALPHA", patient)

    def test_file_size_and_entry_width_unchanged(self):
        before = os.path.getsize(self.src)
        anonymize_twix(self.src, self.out)
        dest = os.path.join(self.out, "scan.dat")
        self.assertEqual(before, os.path.getsize(dest))
        with open(dest, "rb") as f:
            f.seek(8)
            self.assertEqual(len(f.read(152)), 152)

    def test_fixed_field_sweep_preserves_width(self):
        raw = "svs_se_97_ALPHA".encode("latin-1").ljust(64, b"\x00")
        out = TwixAnonymizer._sweep_fixed_field(raw, ["ALPHA^ANNE^^^"])
        self.assertEqual(len(out), 64)
        self.assertNotIn(b"ALPHA", out)

    def test_fixed_field_sweep_keeps_prefix_of_longer_word(self):
        raw = "ALPHABETIC".encode("latin-1").ljust(64, b"\x00")
        out = TwixAnonymizer._sweep_fixed_field(raw, ["ALPHA^ANNE^^^"])
        self.assertIn(b"ALPHABETIC", out)


class TestDriver(unittest.TestCase):
    """Filename handling and collisions."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.indir = os.path.join(self.tmp, "in")
        self.outdir = os.path.join(self.tmp, "out")
        os.makedirs(self.indir)
        os.makedirs(self.outdir)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make(self, name):
        path = os.path.join(self.indir, name)
        build_vb_file(path, header())
        return path

    def test_output_keeps_the_input_filename(self):
        """Output used to be named random.randint(0, 10000)."""
        self._make("meas_MID00100_FID1_svs_se_97.dat")
        anonymize_twix(self.indir, self.outdir)
        self.assertIn("meas_MID00100_FID1_svs_se_97.dat", os.listdir(self.outdir))

    def test_many_files_all_survive(self):
        """Random naming silently lost files to collisions; nothing may be lost."""
        names = [f"meas_MID{i:05d}_FID{i}_svs_se_97.dat" for i in range(40)]
        for n in names:
            self._make(n)
        anonymize_twix(self.indir, self.outdir)
        produced = [f for f in os.listdir(self.outdir) if f.endswith(".dat")]
        self.assertEqual(sorted(produced), sorted(names))

    def test_existing_output_is_not_clobbered_by_default(self):
        self._make("scan.dat")
        sentinel = os.path.join(self.outdir, "scan.dat")
        with open(sentinel, "wb") as f:
            f.write(b"DO NOT TOUCH")
        anonymize_twix(self.indir, self.outdir)
        with open(sentinel, "rb") as f:
            self.assertEqual(f.read(), b"DO NOT TOUCH")

    def test_overwrite_flag_replaces_it(self):
        self._make("scan.dat")
        sentinel = os.path.join(self.outdir, "scan.dat")
        with open(sentinel, "wb") as f:
            f.write(b"DO NOT TOUCH")
        anonymize_twix(self.indir, self.outdir, overwrite=True)
        with open(sentinel, "rb") as f:
            self.assertNotEqual(f.read(), b"DO NOT TOUCH")

    def test_meta_only_writes_no_dat(self):
        self._make("scan.dat")
        anonymize_twix(self.indir, self.outdir, meta_only=True)
        self.assertEqual(
            [f for f in os.listdir(self.outdir) if f.endswith(".dat")], []
        )


class TestAuditCsv(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.indir = os.path.join(self.tmp, "in")
        self.outdir = os.path.join(self.tmp, "out")
        os.makedirs(self.indir)
        os.makedirs(self.outdir)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _csv_rows(self):
        import pandas as pd

        csvs = [f for f in os.listdir(self.outdir) if f.endswith(".csv")]
        self.assertEqual(len(csvs), 1, f"expected one CSV, got {csvs}")
        return pd.read_csv(os.path.join(self.outdir, csvs[0]), index_col=0)

    def test_every_measurement_is_logged(self):
        """Only the last measurement used to be recorded."""
        build_vd_file(os.path.join(self.indir, "scan.dat"), n_measurements=3)
        anonymize_twix(self.indir, self.outdir)
        rows = self._csv_rows()
        self.assertEqual(len(rows), 3)
        self.assertEqual(sorted(rows["measurement"].tolist()), [0, 1, 2])

    def test_rows_name_their_source_file(self):
        build_vb_file(os.path.join(self.indir, "scan_one.dat"), header())
        build_vb_file(os.path.join(self.indir, "scan_two.dat"), header())
        anonymize_twix(self.indir, self.outdir)
        rows = self._csv_rows()
        self.assertEqual(
            sorted(rows["file"].tolist()), ["scan_one.dat", "scan_two.dat"]
        )


class TestIdentifiersRemoved(unittest.TestCase):

    def setUp(self):
        self.out, self.matches = TwixAnonymizer.anonymize_twix_header(header())

    def test_name_gone(self):
        self.assertNotIn("ALPHA", self.out)
        self.assertNotIn("ANNE", self.out)

    def test_name_gone_from_protocol_name_free_text(self):
        """An operator typed the surname into tProtocolName."""
        self.assertIn('"svs_se_97_xxxxx"', self.out)

    def test_mrn_gone(self):
        self.assertNotIn(MRN, self.out)

    def test_dob_gone(self):
        self.assertNotIn(DOB, self.out)

    def test_device_serial_gone_from_its_own_field(self):
        self.assertNotIn(f'"{SERIAL}"', self.out)

    def test_device_serial_gone_from_reference_image_uid(self):
        """The serial is a component of every Siemens-generated UID."""
        self.assertNotIn(SERIAL, self.out)

    def test_institution_gone(self):
        self.assertNotIn("Some Hospital", self.out)
        self.assertNotIn("02115", self.out)

    def test_exam_date_gone(self):
        self.assertNotIn("20231013", self.out)

    def test_acquisition_parameters_untouched(self):
        self.assertIn("1700.000000", self.out)


class TestSweepDoesNotCorruptProtocol(unittest.TestCase):
    """A surname that collides with XProtocol syntax must not break the header."""

    def test_surname_matching_a_keyword(self):
        for surname in ("LONG", "STRING", "PARAM", "PRECISION", "UNIT"):
            original = header().replace(NAME, f"{surname}^ANNE^^^")
            out, _ = TwixAnonymizer.anonymize_twix_header(original)
            self.assertEqual(len(out), len(original), surname)
            self.assertIn("<ParamLong.", out, f"{surname} corrupted ParamLong")
            self.assertIn("<ParamString.", out, f"{surname} corrupted ParamString")
            self.assertIn("<ParamDouble.", out, f"{surname} corrupted ParamDouble")
            self.assertIn("<Precision>", out, f"{surname} corrupted Precision")
            self.assertNotIn(f"{surname}^", out, f"{surname} not removed")

    def test_surname_matching_a_field_name(self):
        original = header().replace(NAME, "PATIENT^ANNE^^^")
        out, _ = TwixAnonymizer.anonymize_twix_header(original)
        self.assertEqual(len(out), len(original))
        self.assertIn('"PatientID"', out)
        self.assertIn('"tProtocolName"', out)

    def test_key_names_all_survive(self):
        import re as _re

        original = header()
        out, _ = TwixAnonymizer.anonymize_twix_header(original)
        key_re = _re.compile(r'<Param\w+\."([^"]+)"')
        self.assertEqual(
            sorted(key_re.findall(original)), sorted(key_re.findall(out))
        )

    def test_name_prefix_of_longer_word_not_swept(self):
        """'ALPHA' must not be clipped out of 'ALPHABETIC'."""
        original = header(
            extra='<ParamString."tBodyPartExamined">  { "ALPHABETIC"  }\n'
        )
        out, _ = TwixAnonymizer.anonymize_twix_header(original)
        self.assertIn("ALPHABETIC", out)
        self.assertNotIn("ALPHA^", out)


class TestStructureGuard(unittest.TestCase):
    """The guard that refuses to return a structurally altered header."""

    def test_length_change_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            TwixAnonymizer._assert_structure_preserved("abc", "abcd")
        self.assertIn("length", str(ctx.exception))

    def test_brace_loss_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            TwixAnonymizer._assert_structure_preserved("{ab}", "(ab)")
        self.assertIn("structure", str(ctx.exception))

    def test_key_name_damage_is_rejected(self):
        good = '<ParamString."PatientID">  { "1"  }\n'
        bad = '<ParamString."xxxxxxxxx">  { "1"  }\n'
        with self.assertRaises(ValueError) as ctx:
            TwixAnonymizer._assert_structure_preserved(good, bad)
        self.assertIn("key names", str(ctx.exception))

    def test_value_change_alone_is_accepted(self):
        good = '<ParamString."PatientID">  { "12345678"  }\n'
        anon = '<ParamString."PatientID">  { "00000000"  }\n'
        TwixAnonymizer._assert_structure_preserved(good, anon)


if __name__ == "__main__":
    unittest.main(verbosity=2)
