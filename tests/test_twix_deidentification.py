"""Tests for the TWIX header anonymizer.

Built around a synthetic VB-format TWIX file, so these run without any real
patient data. Every name, MRN, date and serial below is invented.

The central invariant is that the anonymized header is the SAME LENGTH as the
original. A TWIX header carries byte offsets to the measurement data, so a
replacement that changes the length shifts everything after it and the file
stops being readable.
"""

import os
import re
import struct
import sys
import tempfile
import unittest

import shutil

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
        "PatientHeight": '<ParamDouble."flPatientHeight">  { <Unit> "[mm]"  <Precision> 6  1600.000000  }\n',
        "DeviceSerialNumber": f'<ParamString."DeviceSerialNumber">  {{ "{SERIAL}"  }}\n',
        "FrameOfReference": f'<ParamString."FrameOfReference">  {{ "{FRAME_UID}"  }}\n',
        "tReferenceImage0": f'<ParamString."tReferenceImage0">  {{ "{REF_UID}"  }}\n',
        "InstitutionName": '<ParamString."InstitutionName">  { "Some Hospital"  }\n',
        "InstitutionAddress": '<ParamString."InstitutionAddress">  { "1 Road, Town 02115"  }\n',
        "PatientLOID": '<ParamString."PatientLOID">  { "1.2.840.99999.1"  }\n',
        "tProtocolName": '<ParamString."tProtocolName">  { "svs_se_97_ALPHA"  }\n',
        "TR": '<ParamDouble."TR">  { <Precision> 6  1700.000000  }\n',
        "flMagneticFieldStrength": '<ParamDouble."flMagneticFieldStrength">  { <Precision> 6  2.893620  }\n',
        "PatientPosition": '<ParamString."PatientPosition">  { "HFS"  }\n',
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
        before = read_raid_entries(self.src)
        self.assertEqual(before[0][1], "svs_se_97_ALPHA")

        anonymize_twix(self.src, self.out, keep_non_identifiers=True)
        after = read_raid_entries(os.path.join(self.out, "scan.dat"))
        for _, protocol in after:
            self.assertNotIn("ALPHA", protocol)
            self.assertIn("svs_se_97", protocol)

    def test_patient_name_field_cleared(self):
        anonymize_twix(self.src, self.out, keep_non_identifiers=True)
        for patient, _ in read_raid_entries(os.path.join(self.out, "scan.dat")):
            self.assertNotIn("ALPHA", patient)

    def test_file_size_and_entry_width_unchanged(self):
        before = os.path.getsize(self.src)
        anonymize_twix(self.src, self.out, keep_non_identifiers=True)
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


class TestDriver(unittest.TestCase):
    """Filename handling, collisions and in-place replacement."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.indir = os.path.join(self.tmp, "in")
        self.outdir = os.path.join(self.tmp, "out")
        os.makedirs(self.indir)
        os.makedirs(self.outdir)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make(self, name, age="37.000000"):
        path = os.path.join(self.indir, name)
        build_vb_file(path, header(age=age))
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
        self.assertEqual(len(produced), len(names))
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

    def test_in_place_replaces_the_original_and_leaves_no_temp(self):
        src = self._make("scan.dat")
        before_size = os.path.getsize(src)
        with open(src, "rb") as f:
            self.assertIn(b"ALPHA", f.read())

        anonymize_twix(self.indir, self.outdir, in_place=True)

        self.assertEqual(os.path.getsize(src), before_size)
        with open(src, "rb") as f:
            self.assertNotIn(b"ALPHA", f.read())
        leftovers = [f for f in os.listdir(self.indir) if f.endswith(".tmp")]
        self.assertEqual(leftovers, [])
        self.assertEqual(
            [f for f in os.listdir(self.outdir) if f.endswith(".dat")], []
        )

    def test_meta_only_writes_no_dat(self):
        self._make("scan.dat")
        anonymize_twix(self.indir, self.outdir, meta_only=True)
        self.assertEqual(
            [f for f in os.listdir(self.outdir) if f.endswith(".dat")], []
        )

    def test_meta_only_leaves_the_input_untouched(self):
        src = self._make("scan.dat")
        before = open(src, "rb").read()
        anonymize_twix(self.indir, self.outdir, meta_only=True, in_place=True)
        self.assertEqual(open(src, "rb").read(), before)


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


class TestLengthPreserved(unittest.TestCase):
    """The one invariant that cannot be broken."""

    def test_header_length_unchanged(self):
        original = header()
        out, _ = TwixAnonymizer.anonymize_twix_header(original)
        self.assertEqual(len(out), len(original))

    def test_header_length_unchanged_keeping_non_identifiers(self):
        original = header()
        out, _ = TwixAnonymizer.anonymize_twix_header(
            original, keep_non_identifiers=True
        )
        self.assertEqual(len(out), len(original))

    def test_header_length_unchanged_for_aggregated_age(self):
        for age in ("92.000000", "103.000000", "9.000000"):
            original = header(age=age)
            out, _ = TwixAnonymizer.anonymize_twix_header(
                original, keep_non_identifiers=True
            )
            self.assertEqual(len(out), len(original), age)

    def test_file_size_unchanged_end_to_end(self):
        tmp = tempfile.mkdtemp()
        src = os.path.join(tmp, "in.dat")
        build_vb_file(src, header())
        before = os.path.getsize(src)
        with open(src, "rb") as fin, open(os.path.join(tmp, "out.dat"), "wb") as fout:
            TwixAnonymizer.anonymize_twix_vb(fin, fout)
        after = os.path.getsize(os.path.join(tmp, "out.dat"))
        self.assertEqual(before, after)


class TestIdentifiersRemoved(unittest.TestCase):

    def setUp(self):
        self.out, self.matches = TwixAnonymizer.anonymize_twix_header(
            header(), keep_non_identifiers=True
        )

    def test_name_gone(self):
        self.assertNotIn("ALPHA", self.out)
        self.assertNotIn("ANNE", self.out)

    def test_name_gone_from_protocol_name_free_text(self):
        """An operator typed the surname into tProtocolName."""
        self.assertNotIn("ALPHA", self.out)
        self.assertIn("svs_se_97", self.out)

    def test_mrn_gone(self):
        self.assertNotIn(MRN, self.out)

    def test_dob_gone_even_when_keeping_non_identifiers(self):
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


class TestNonIdentifiersPreserved(unittest.TestCase):

    def test_sex_weight_height_kept(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(
            header(), keep_non_identifiers=True
        )
        self.assertIn('<ParamLong."lPatientSex">  { 2  }', out)
        self.assertIn("81.647003", out)
        self.assertIn("1600.000000", out)

    def test_sex_weight_height_removed_by_default(self):
        """Default keeps the tool's original, more aggressive behaviour."""
        out, _ = TwixAnonymizer.anonymize_twix_header(header())
        self.assertNotIn("81.647003", out)
        self.assertNotIn('<ParamLong."lPatientSex">  { 2  }', out)

    def test_acquisition_parameters_never_touched(self):
        for keep in (True, False):
            out, _ = TwixAnonymizer.anonymize_twix_header(
                header(), keep_non_identifiers=keep
            )
            self.assertIn("1700.000000", out, f"TR lost (keep={keep})")
            self.assertIn("2.893620", out, f"B0 lost (keep={keep})")
            self.assertIn('"HFS"', out, f"PatientPosition lost (keep={keep})")


class TestAgeRule(unittest.TestCase):
    """Safe Harbor: ages up to 89 may stay, over 89 must be aggregated."""

    def _age_in(self, out):
        m = re.search(r'flPatientAge">\s*\{\s*<Precision> \d+\s*([\d.]+)', out)
        return m.group(1) if m else None

    def test_age_under_89_kept(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(
            header(age="37.000000"), keep_non_identifiers=True
        )
        self.assertEqual(self._age_in(out), "37.000000")

    def test_age_89_kept(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(
            header(age="89.000000"), keep_non_identifiers=True
        )
        self.assertEqual(self._age_in(out), "89.000000")

    def test_age_over_89_aggregated_to_90(self):
        out, matches = TwixAnonymizer.anonymize_twix_header(
            header(age="92.000000"), keep_non_identifiers=True
        )
        self.assertTrue(self._age_in(out).startswith("90."))
        self.assertEqual(matches.get("Patient_age_aggregated"), "90+")

    def test_age_over_89_with_wider_value_keeps_width(self):
        original = header(age="103.000000")
        out, _ = TwixAnonymizer.anonymize_twix_header(
            original, keep_non_identifiers=True
        )
        self.assertEqual(len(self._age_in(out)), len("103.000000"))
        self.assertTrue(self._age_in(out).startswith("90."))

    def test_age_zeroed_by_default(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(header(age="37.000000"))
        self.assertEqual(self._age_in(out), "00.000000")


class TestMissingFieldsDoNotCrash(unittest.TestCase):
    """Every one of these raised before: the guards were missing."""

    def test_no_institution_address(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(header(omit=("InstitutionAddress",)))
        self.assertNotIn("ALPHA", out)

    def test_no_frame_of_reference(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(header(omit=("FrameOfReference",)))
        self.assertNotIn("ALPHA", out)

    def test_no_patient_name(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(header(omit=("PatientName",)))
        self.assertNotIn(MRN, out)

    def test_short_uid_does_not_index_error(self):
        short = header(omit=("FrameOfReference",))
        short += '<ParamString."FrameOfReference">  { "1.2.3"  }\n'
        out, _ = TwixAnonymizer.anonymize_twix_header(short)
        self.assertNotIn("ALPHA", out)

    def test_almost_empty_header(self):
        out, _ = TwixAnonymizer.anonymize_twix_header("### ASCCONV BEGIN ###\n")
        self.assertEqual(out, "### ASCCONV BEGIN ###\n")


class TestSweepDoesNotCorruptProtocol(unittest.TestCase):
    """A surname that collides with XProtocol syntax must not break the header."""

    def test_surname_matching_a_keyword(self):
        for surname in ("LONG", "STRING", "PARAM", "PRECISION", "UNIT"):
            original = header().replace(NAME, f"{surname}^ANNE^^^")
            out, _ = TwixAnonymizer.anonymize_twix_header(
                original, keep_non_identifiers=True
            )
            self.assertEqual(len(out), len(original), surname)
            self.assertIn("<ParamLong.", out, f"{surname} corrupted ParamLong")
            self.assertIn("<ParamString.", out, f"{surname} corrupted ParamString")
            self.assertIn("<ParamDouble.", out, f"{surname} corrupted ParamDouble")
            self.assertIn("<Precision>", out, f"{surname} corrupted Precision")
            self.assertNotIn(f"{surname}^", out, f"{surname} not removed")

    def test_surname_matching_a_field_name(self):
        original = header().replace(NAME, "PATIENT^ANNE^^^")
        out, _ = TwixAnonymizer.anonymize_twix_header(
            original, keep_non_identifiers=True
        )
        self.assertEqual(len(out), len(original))
        self.assertIn('"PatientID"', out)
        self.assertIn('"tProtocolName"', out)

    def test_key_names_all_survive(self):
        original = header()
        out, _ = TwixAnonymizer.anonymize_twix_header(
            original, keep_non_identifiers=True
        )
        key_re = re.compile(r'<Param\w+\."([^"]+)"')
        self.assertEqual(
            sorted(key_re.findall(original)), sorted(key_re.findall(out))
        )

    def test_name_prefix_of_longer_word_not_swept(self):
        """'ALPHA' must not be clipped out of 'ALPHABET'."""
        original = header(
            extra='<ParamString."tBodyPartExamined">  { "ALPHABETIC"  }\n'
        )
        out, _ = TwixAnonymizer.anonymize_twix_header(
            original, keep_non_identifiers=True
        )
        self.assertIn("ALPHABETIC", out)
        self.assertNotIn("ALPHA^", out)

    def test_name_embedded_after_underscore_is_swept(self):
        """The case \\b would miss: '_ALPHA' at the end of a protocol name."""
        out, _ = TwixAnonymizer.anonymize_twix_header(
            header(), keep_non_identifiers=True
        )
        self.assertIn('"svs_se_97_xxxxx"', out)


class TestAsccconvSection(unittest.TestCase):
    """A twix header repeats the protocol in ASCCONV syntax: key = "value".

    These cases come from real XA60 data, where sweeping only inside braces
    reached the XProtocol tree and left the scanner serial intact in the
    ASCCONV copies of tReferenceImage0/1/2.
    """

    ASCCONV = (
        "### ASCCONV BEGIN object=MrProtDataImpl@MrProtocolData ###\n"
        'tProtocolName\t = \t"svs_se_30_ALPHA"\n'
        'tReferenceImage0\t = \t"1.3.12.2.1107.5.2.19.' + SERIAL + '.300000260723"\n'
        'tSequenceFileName\t = \t"%SiemensSeq%\\svs_se"\n'
        "### ASCCONV END ###\n"
    )

    def test_serial_swept_from_asccconv_reference_uid(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(header(extra=self.ASCCONV))
        self.assertNotIn(SERIAL, out)

    def test_name_swept_from_asccconv_protocol_name(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(header(extra=self.ASCCONV))
        self.assertNotIn("ALPHA", out)
        self.assertIn("svs_se_30", out)

    def test_asccconv_structure_intact(self):
        original = header(extra=self.ASCCONV)
        out, _ = TwixAnonymizer.anonymize_twix_header(original)
        self.assertEqual(len(out), len(original))
        self.assertIn("### ASCCONV BEGIN", out)
        self.assertIn("### ASCCONV END ###", out)
        self.assertIn("tReferenceImage0", out)
        self.assertIn("%SiemensSeq%", out)


class TestUidCoverage(unittest.TestCase):
    """UID fields found on real XA60 data that earlier versions missed."""

    STUDY_UID = "1.2.840.114350.2.362.2.798268.2.1814423086.1"

    def test_case_variant_key_is_matched(self):
        """An XA60 header carries both StudyLOID and StudyLoid."""
        out, _ = TwixAnonymizer.anonymize_twix_header(
            header(extra=f'<ParamString."StudyLoid">  {{ "{self.STUDY_UID}"  }}\n')
        )
        self.assertNotIn(self.STUDY_UID, out)

    def test_study_instance_uid_is_cleared(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(
            header(
                extra=f'<ParamString."StudyInstanceUID">  {{ "{self.STUDY_UID}"  }}\n'
            )
        )
        self.assertNotIn(self.STUDY_UID, out)

    def test_uid_swept_from_a_second_copy_elsewhere(self):
        """Clearing the field is not enough: the UID repeats in ASCCONV."""
        extra = (
            f'<ParamString."StudyInstanceUID">  {{ "{self.STUDY_UID}"  }}\n'
            "### ASCCONV BEGIN ###\n"
            f'tStudyUid\t = \t"{self.STUDY_UID}"\n'
            "### ASCCONV END ###\n"
        )
        out, _ = TwixAnonymizer.anonymize_twix_header(header(extra=extra))
        self.assertNotIn(self.STUDY_UID, out)
        self.assertNotIn("1814423086", out)


COMMENT_FIELDS = (
    "CommentsOnThePerformedProcedureStep",
    "sComment",
    "tImageComment",
    "SequenceImageComment",
    "tSequenceImageComment",
)


class TestFreeTextFields(unittest.TestCase):
    """Phone number and operator comment boxes, found on real XA60 data.

    All of these were empty on the file this was checked against, so the
    populated cases below are synthetic -- which is the point of having them.
    """

    LEAK = "call BRAVO 617-555-0142 re MRN 23147655"

    def test_phone_number_is_removed(self):
        out, matches = TwixAnonymizer.anonymize_twix_header(
            header(extra='<ParamString."PhoneNumber">  { "617-555-0142"  }\n')
        )
        self.assertNotIn("617-555-0142", out)
        self.assertEqual(matches["PhoneNumber"], "617-555-0142")

    def test_phone_number_is_removed_when_keeping_non_identifiers(self):
        """A telephone number is a Safe Harbor identifier under any policy."""
        out, _ = TwixAnonymizer.anonymize_twix_header(
            header(extra='<ParamString."PhoneNumber">  { "617-555-0142"  }\n'),
            keep_non_identifiers=True,
        )
        self.assertNotIn("617-555-0142", out)

    def test_every_comment_field_is_removed(self):
        for field in COMMENT_FIELDS:
            with self.subTest(field=field):
                out, matches = TwixAnonymizer.anonymize_twix_header(
                    header(extra=f'<ParamString."{field}">  {{ "{self.LEAK}"  }}\n')
                )
                self.assertNotIn(self.LEAK, out)
                self.assertNotIn("617-555-0142", out)
                self.assertEqual(matches[field], self.LEAK)

    def test_comment_field_is_removed_when_keeping_non_identifiers(self):
        """Free text cannot be verified identifier-free, so it always goes."""
        for field in COMMENT_FIELDS:
            with self.subTest(field=field):
                out, _ = TwixAnonymizer.anonymize_twix_header(
                    header(extra=f'<ParamString."{field}">  {{ "{self.LEAK}"  }}\n'),
                    keep_non_identifiers=True,
                )
                self.assertNotIn(self.LEAK, out)

    def test_empty_comment_fields_are_left_alone(self):
        """The usual case on real data: '{ }' with no quoted value at all."""
        extra = (
            "".join(f'<ParamString."{f}">{{ }}\n' for f in COMMENT_FIELDS)
            + '<ParamString."PhoneNumber">{ }\n'
        )
        before = header(extra=extra)
        out, _ = TwixAnonymizer.anonymize_twix_header(before)
        self.assertEqual(len(out), len(before))
        for field in COMMENT_FIELDS:
            self.assertIn(f'<ParamString."{field}">{{ }}\n', out)

    def test_length_preserved(self):
        before = header(
            extra=f'<ParamString."tImageComment">  {{ "{self.LEAK}"  }}\n'
        )
        out, _ = TwixAnonymizer.anonymize_twix_header(before)
        self.assertEqual(len(out), len(before))


class TestParamArrayFreeText(unittest.TestCase):
    """StudyComment is a ParamArray, not a ParamString."""

    LEAK = "discussed with Dr CHARLIE"

    def _array(self, *values):
        entries = (
            "".join(f'          {{ "{v}" }}\n' for v in values) or "          { }\n"
        )
        return (
            '        <ParamArray."StudyComment">\n'
            "        {\n"
            "          <DefaultSize> 1\n"
            "          <MaxSize> 50\n"
            '          <Default> <ParamString."">{ }\n'
            f"{entries}"
            "        }\n"
        )

    def test_array_entry_is_blanked(self):
        out, matches = TwixAnonymizer.anonymize_twix_header(
            header(extra=self._array(self.LEAK))
        )
        self.assertNotIn(self.LEAK, out)
        self.assertNotIn("CHARLIE", out)
        self.assertEqual(matches["StudyComment"], self.LEAK)

    def test_every_entry_is_blanked(self):
        out, matches = TwixAnonymizer.anonymize_twix_header(
            header(extra=self._array("first note", "second note"))
        )
        self.assertNotIn("first note", out)
        self.assertNotIn("second note", out)
        self.assertEqual(matches["StudyComment"], "first note | second note")

    def test_array_scaffolding_survives(self):
        before = header(extra=self._array(self.LEAK))
        out, _ = TwixAnonymizer.anonymize_twix_header(before)
        self.assertEqual(len(out), len(before))
        self.assertIn("<DefaultSize> 1", out)
        self.assertIn("<MaxSize> 50", out)
        self.assertIn('<Default> <ParamString."">{ }', out)
        self.assertIn('<ParamArray."StudyComment">', out)

    def test_empty_array_is_untouched(self):
        block = self._array()
        out, matches = TwixAnonymizer.anonymize_twix_header(header(extra=block))
        self.assertIn(block, out)
        self.assertNotIn("StudyComment", matches)

    def test_fields_after_the_array_are_untouched(self):
        """A mis-scanned block extent would eat the rest of the header."""
        extra = self._array(self.LEAK) + '<ParamString."Keeper">  { "KEEPME"  }\n'
        out, _ = TwixAnonymizer.anonymize_twix_header(header(extra=extra))
        self.assertIn('"KEEPME"', out)
        self.assertIn('"HFS"', out)

    def test_two_copies_of_the_array_are_both_blanked(self):
        """The protocol is stored twice over, so the array appears twice."""
        out, _ = TwixAnonymizer.anonymize_twix_header(
            header(extra=self._array(self.LEAK) + self._array(self.LEAK))
        )
        self.assertNotIn(self.LEAK, out)


class TestMeasUidIsLeftAlone(unittest.TestCase):
    """The ParamLong MeasUID is deliberately not touched.

    It is a per-acquisition counter, not a durable identifier, and the same
    integer is repeated in the fields that cross-reference the measurement --
    ReferenceUid, lSensMapUID, lChannelMixingUID, ChannelMixingMatrixID,
    SimuResultID. Zeroing MeasUID alone would leave the value recoverable from
    any of those while breaking the cross-reference for anything that resolves
    a sensitivity map by matching them. Do all of them or none; none is the
    choice here. This test pins it so it is not reversed by accident.

    A MeasUID stored as a quoted ParamString is still cleared, by the existing
    field list -- that behaviour predates this and is left as it was.
    """

    def test_param_long_meas_uid_survives(self):
        out, _ = TwixAnonymizer.anonymize_twix_header(
            header(extra='<ParamLong."MeasUID">{ 372 }\n')
        )
        self.assertIn('<ParamLong."MeasUID">{ 372 }\n', out)

    def test_cross_reference_fields_survive(self):
        extra = (
            '<ParamLong."ReferenceUid">{ 372 }\n'
            '<ParamLong."lSensMapUID">{ 372 }\n'
            '<ParamLong."lChannelMixingUID">{ 372 }\n'
        )
        out, _ = TwixAnonymizer.anonymize_twix_header(header(extra=extra))
        self.assertEqual(out.count("{ 372 }"), 3)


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

    def test_guard_runs_on_every_real_anonymization(self):
        for keep in (True, False):
            for age in ("37.000000", "92.000000"):
                TwixAnonymizer.anonymize_twix_header(
                    header(age=age), keep_non_identifiers=keep
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
