#!/usr/bin/env python

# -*- coding: utf-8 -*-

# @ Moritz Rempe, moritz.rempe@uk-essen.de
# Institute for Artifical Intelligence in Medicine,
# University Medicine Essen
import re
import struct
from pathlib import Path
import logging
from typing import IO
from tqdm import tqdm
from glob import glob
import pandas as pd
import os
from datetime import datetime

logging.basicConfig(
    encoding="utf-8", level=logging.DEBUG, format="%(levelname)s - %(message)s"
)

class TwixAnonymizer:
    def __init__(
        self,
        filename: str,
        save_path: str,
        csv_path: str = None,
        meta_only: bool = False,
        keep_non_identifiers: bool = False,
        in_place: bool = False,
        overwrite: bool = False,
    ) -> None:
        """
        Anonymizes TWIX files by replacing sensitive information with placeholders.

        Args:
            filename (str): The path to the TWIX file to be anonymized.
            save_path (str): The directory where the anonymized TWIX file will be saved.
            csv_path (str, optional): The path to the CSV file where the matches will be written. Defaults to None.
            meta_only (bool, optional): If True, only save the metadata, but do not write anonymized file. Defaults to False.
            keep_non_identifiers (bool, optional): Keep header fields that are not HIPAA Safe Harbor identifiers (patient sex, weight, height, protocol version), and aggregate ages over 89 to 90 instead of removing every age. Date of birth is removed either way. Defaults to False, which removes all of them.
            in_place (bool, optional): Write to a temporary file beside the input and atomically replace it, instead of writing into save_path. Defaults to False.
            overwrite (bool, optional): Replace an existing output file of the same name instead of skipping it. Defaults to False.

        Attributes:
            filename (str): The path to the TWIX file to be anonymized.
            save_path (str): The directory where the anonymized TWIX file will be saved.
            csv_path (str): The path to the CSV file where the matches will be written.
            matches (dict): A dictionary of the matched values during anonymization.
            meta_only (bool, optional): If True, only save the metadata, but do not write anonymized file. Defaults to False.

        Methods:
            read_and_anonymize: Reads a TWIX file, determines its type, and performs anonymization based on the file type.
            write_csv: Writes a dictionary of matches to a CSV file.
            anonymize_twix_header: Anonymizes the header string of a TWIX file by replacing sensitive information with placeholders.
            anonymize_twix_vd: Anonymizes a TWIX VD file.
            anonymize_twix_vb: Anonymizes a TWIX VB file.
        """
        self.filename = filename
        self.save_path = save_path
        self.csv_path = csv_path
        self.meta_only = meta_only
        self.keep_non_identifiers = keep_non_identifiers
        self.in_place = in_place
        self.overwrite = overwrite
        self.matches = []

    def read_and_anonymize(self) -> None:
        """
        Reads the file, determines its type, and performs anonymization based on the file type.

        This method reads the file specified by `self.filename` and determines its type by checking the first two uints in the header.
        Based on the file type, it performs anonymization using the appropriate method (`anonymize_twix_vd` or `anonymize_twix_vb`).
        The anonymized data is then written to a new file in the `self.save_path` directory.
        If `self.meta_only` is True, only the metadata is anonymized and the anonymized data file is deleted.

        Returns:
            None
        """
        source = Path(self.filename)
        self.source_name = source.name

        # The output keeps the input's filename.
        #
        # This used to be f"{random.randint(0, 10000)}.dat" with no existence
        # check, which had two consequences: filenames that encode the
        # acquisition were destroyed, and for a few hundred files drawn from
        # 10,001 names collisions were a near certainty -- roughly n^2/2N of
        # them silently overwriting each other with no error.
        if self.in_place:
            # Temp file beside the original, so the replace below is an atomic
            # rename on the same filesystem rather than a copy across devices.
            destination = source.with_name(source.name + ".anon.tmp")
        else:
            destination = Path(self.save_path, source.name)
            if destination.exists() and not self.overwrite:
                logging.warning(
                    f"{destination} already exists, skipping. "
                    f"Pass overwrite=True to replace it."
                )
                self.matches = []
                return

        with open(source, "rb") as fin:
            # we can tell the type of file from the first two uints in the header
            first_uint, second_uint = struct.unpack("II", fin.read(8))

            # reset the file pointer before giving to specific function
            fin.seek(0)

            with open(destination, "wb") as fout:
                if first_uint == 0 and second_uint <= 64:
                    _, self.matches = self.anonymize_twix_vd(
                        fin, fout, meta_only=self.meta_only,
                        keep_non_identifiers=self.keep_non_identifiers,
                    )
                else:
                    _, self.matches = self.anonymize_twix_vb(
                        fin, fout, meta_only=self.meta_only,
                        keep_non_identifiers=self.keep_non_identifiers,
                    )

        if self.meta_only:
            os.remove(destination)
        elif self.in_place:
            # Replace only after the whole file has been written and closed, so
            # an interrupted run leaves the original intact and a stray .tmp
            # behind rather than a half-written original.
            os.replace(destination, source)

        self.write_csv()

    def write_csv(self) -> None:
        """
        Write the matches to a CSV file.

        This method takes the matches stored in the `self.matches` attribute and writes them to a CSV file.
        If a `csv_path` is provided, the matches are appended to an existing CSV file or a new file is created.
        If no `csv_path` is provided, the matches are written to a new CSV file with the same name as the input file.

        Returns:
            None
        """

        if not self.matches:
            return

        # One row per measurement, keyed by the file it came from. The file is
        # named rather than given a random id, so a row can be traced back.
        rows = [
            {"file": getattr(self, "source_name", Path(self.filename).name), **m}
            for m in self.matches
        ]
        df = pd.DataFrame(rows)

        target = self.csv_path or (
            Path(self.filename).with_suffix(".csv")
        )
        if self.csv_path and Path(self.csv_path).is_file():
            df_orig = pd.read_csv(self.csv_path, index_col=0)
            df = pd.concat([df_orig, df], ignore_index=True)
        df.to_csv(target, mode="w")

    @staticmethod
    def _get_date(date_str: str) -> str:
        """
        Converts a date string in the format "%d%m%y" to the format "%y%m%d".

        Args:
            date_str (str): The date string to be converted.

        Returns:
            str: The converted date string in the format "%Y-%m-%d".
        """
        # Parse the string into a datetime object
        date_obj = datetime.strptime(date_str, "%y%m%d")

        # Format the datetime object into the desired format
        formatted_date = date_obj.strftime("%Y-%m-%d")

        return formatted_date

    @staticmethod
    def anonymize_twix_header(
        header_string: str, keep_non_identifiers: bool = False
    ) -> str | dict:
        """
        Anonymizes the header string of a TWIX file by replacing sensitive information with placeholders.

        Args:
            header_string (str): The header string of the TWIX file.

        Returns:
            tuple: A tuple containing the anonymized header string and a dictionary of the matched values.

        Credit:
            This method was partially adapted from the original implementation by the authors of https://github.com/openmrslab/suspect/blob/master/suspect/io/twix.py
        """
        number_buffer = {
            "Patient_id": r"(<ParamString.\"PatientID\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            "Device_serial": r"(<ParamString.\"DeviceSerialNumber\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            "Exam_memory_uid": r"(<ParamString.\"ExamMemoryUID\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            # LOID/UID fields are generated below, because Siemens spells them
            # inconsistently and there are more of them than this list had.
            "Study": r"(<ParamString.\"Study\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            "FrameOfReference": r"(<ParamString.\"FrameOfReference\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            "Patient": r"(<ParamString.\"Patient\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            "MeasUID": r"(<ParamString.\"MeasUID\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            # Localizer image UIDs. Siemens-generated UIDs embed the scanner
            # serial number and the acquisition timestamp as components, so
            # these carry a device identifier and a date even though neither is
            # named here.
            "tReferenceImage0": r"(<ParamString.\"tReferenceImage0\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            "tReferenceImage1": r"(<ParamString.\"tReferenceImage1\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            "tReferenceImage2": r"(<ParamString.\"tReferenceImage2\">\s*\{\s*\")(.+)(\"\s*\}\n)",
        }

        # Study- and institution-scoped unique identifiers -- the Safe Harbor
        # "any other unique identifying number, characteristic, or code"
        # category. Two reasons these are generated rather than listed:
        #
        # Siemens spells them inconsistently, and inconsistently within a
        # single header: an XA60 header carries both StudyLOID and StudyLoid,
        # so the key is matched case-insensitively.
        #
        # Some carry neither the scanner serial nor a date, so the value sweeps
        # further down cannot reach them. On real XA60 data StudyInstanceUID
        # held a full study UID issued by the hospital's record system,
        # untouched by everything else here.
        for _uid_field in (
            "PatientLOID",
            "StudyLOID",
            "SeriesLOID",
            "DefaultSeriesLoid",
            "StudyInstanceUID",
            "SeriesInstanceUID",
            "SOPInstanceUID",
            "ReferencedSOPInstanceUID",
            "tCurrentMppsLoid",
            "ParentLoid",
            "ParentUid",
        ):
            number_buffer[_uid_field] = (
                r"(<ParamString.\"(?i:"
                + _uid_field
                + r")\">\s*\{\s*\")(.+)(\"\s*\}\n)"
            )
        x_buffer = {
            "Patient_name": r"(<ParamString.\"t?Patients?Name\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*\")(.+)(\"\s*\}\n)",
            "InstitutionAddress": r"(<ParamString.\"InstitutionAddress\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*\")(.+)(\"\s*\}\n)",
            "InstitutionName": r"(<ParamString.\"InstitutionName\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*\")(.+)(\"\s*\}\n)",
            # Telephone number: Safe Harbor identifier in its own right.
            "PhoneNumber": r"(<ParamString.\"\w*PhoneNumber\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*\")(.+)(\"\s*\}\n)",
            # Operator free text. None of these is a named identifier, so the
            # value sweeps further down would be the obvious treatment -- but a
            # sweep can only remove identifiers it already knows about, and the
            # whole point of a free-text box is that anything can be typed into
            # it: a referring clinician's name, a relative's phone number, an
            # MRN for a different patient. There is no way to verify a comment
            # is identifier-free, so comments are removed outright under both
            # policies. An empty field (the usual case -- all of these were
            # empty on the XA60 file this was checked against) has no quoted
            # value, so the pattern does not match and nothing changes.
            "CommentsOnThePerformedProcedureStep": r"(<ParamString.\"CommentsOnThePerformedProcedureStep\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*\")(.+)(\"\s*\}\n)",
            "sComment": r"(<ParamString.\"sComment\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*\")(.+)(\"\s*\}\n)",
            "tImageComment": r"(<ParamString.\"tImageComment\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*\")(.+)(\"\s*\}\n)",
            "SequenceImageComment": r"(<ParamString.\"SequenceImageComment\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*\")(.+)(\"\s*\}\n)",
            "tSequenceImageComment": r"(<ParamString.\"tSequenceImageComment\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*\")(.+)(\"\s*\}\n)",
        }

        # Free text held in a ParamArray rather than a ParamString. StudyComment
        # is an array on XA60, so no single-field pattern can reach its entries.
        array_text_fields = ("StudyComment",)
        # Date of birth is a Safe Harbor identifier in its own right, so it is
        # removed whatever the policy.
        zero_buffer = {
            "Patient_birthday": r"(<ParamString.\"PatientBirthDay\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*\")(\d{8})(\"\s*\}\n)",
        }

        # None of these is a HIPAA Safe Harbor identifier: sex, weight, height
        # and the protocol version carry no identity on their own, and they are
        # often wanted as analysis covariates. Under the default policy they are
        # removed, matching the tool's original behaviour; with
        # keep_non_identifiers they are preserved.
        non_identifier_buffer = {
            "Patient_gender": r"(<ParamLong.\"l?PatientSex\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*)(\d+)(\s*\}\n)",
            "Patient_weight": r"(<ParamDouble.\"flUsedPatientWeight\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*<Precision> \d+\s*)(\d+\.\d*)(\s*\}\n)",
            "Patient_height": r"(<ParamDouble.\"flPatientHeight\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*<Unit> \"\[mm\]\"\s*<Precision> \d+\s*)(\d+\.\d*)(\s*\}\n)",
            "ulVersion": r"(<ParamLong.\"ulVersion\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*)(\d+)(\s*\}\n)",
        }

        # Age is the one field Safe Harbor treats by value rather than by name:
        # ages over 89 must be aggregated, ages up to 89 may be kept as-is.
        age_buffer = r"(<ParamDouble.\"flPatientAge\">\s*\{(\s*<Visible>\s*\"true\"\s*)?\s*<Precision> \d+\s*)(\d+\.\d*)(\s*\}\n)"
        meta_buffer = {
            "tBodyPartExamined": r"(<ParamString.\"tBodyPartExamined\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            "Sequence": r"(<ParamString.\"SequenceDescription\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            "TurboFactor": r"(<ParamLong.\"TurboFactor\">\s*\{\s*)(\d+)(\s*\}\n)",
            "ReadoutOversamplingFactor": r"(<ParamDouble.\"ReadoutOversamplingFactor\">\s*\{\s*<Precision> \d+\s*)(\d+\.\d*)(\s*\}\n)",
            "NSlc": r"(<ParamLong.\"NSlc\">\s*\{\s*)(\d+)(\s*\}\n)",
            "PhaseEncodingLines": r"(<ParamLong.\"PhaseEncodingLines\">\s*\{\s*)(\d+)(\s*\}\n)",
            "ReadFoV": r"(<ParamDouble.\"ReadFoV\">\s*\{\s*<Precision> \d+\s*)(\d+\.\d*)(\s*\}\n)",
            "PhaseFoV": r"(<ParamDouble.\"PhaseFoV\">\s*\{\s*<Precision> \d+\s*)(\d+\.\d*)(\s*\}\n)",
            "PhaseResolution": r"(<ParamDouble.\"PhaseResolution\">\s*\{\s*<Precision> \d+\s*)(\d+\.\d*)(\s*\}\n)",
            "TR": r"(<ParamDouble.\"TR\">\s*\{\s*<Precision> \d+\s*)(\d+\.\d*)(\s*\}\n)",
            "TI": r"(<ParamDouble.\"TI\">\s*\{\s*<Precision> \d+\s*)(\d+\.\d*)(\s*\}\n)",
            "flMagneticFieldStrength": r"(<ParamDouble.\"flMagneticFieldStrength\">\s*\{\s*<Precision> \d+\s*)(\d+\.\d*)(\s*\}\n)",
            "PatientPosition": r"(<ParamString.\"PatientPosition\">\s*\{\s*\")(.+)(\"\s*\}\n)",
            # Free text an operator types at the console. Not a Safe Harbor
            # identifier in itself, so it is not blanket-removed -- but it is a
            # place names and initials end up, so it is recorded here for
            # inspection and the value sweeps below clean identifiers out of it.
            "tProtocolName": r"(<ParamString.\"tProtocolName\">\s*\{\s*\")(.+)(\"\s*\}\n)",
        }

        matches = {}
        original_header = header_string

        # Capture the values that need sweeping out of free text BEFORE their
        # own fields are overwritten.
        #
        # This block used to index .group(2) and .split(".")[10] with no guards,
        # so a header lacking FrameOfReference, or carrying a UID with fewer
        # components, raised AttributeError or IndexError and killed the run
        # mid-batch. The whitespace was also matched literally ('>  { ') while
        # every other pattern here uses \s*.
        exam_date = None
        device_serial = None
        frame_match = re.search(
            r"<ParamString.\"FrameOfReference\">\s*\{\s*(\".+\")\s*\}\n", header_string
        )
        if frame_match:
            uid_parts = frame_match.group(1).split(".")
            # Siemens UID shape: 1.3.12.2.1107.5.2.<n>.<serial>.<n>.<timestamp>...
            # Read the timestamp from the end rather than a fixed index, so a
            # UID with a different number of leading components still parses.
            for part in uid_parts:
                digits = part.strip('"')
                if len(digits) >= 14 and digits.isdigit():
                    exam_date = digits[2:8]
                    break
            if len(uid_parts) > 8:
                candidate = uid_parts[8].strip('"')
                if candidate.isdigit():
                    device_serial = candidate
        if exam_date:
            matches["Exam_date"] = TwixAnonymizer._get_date(exam_date)

        serial_match = re.search(
            r"<ParamString.\"DeviceSerialNumber\">\s*\{\s*\"(.+)\"\s*\}\n",
            header_string,
        )
        if serial_match:
            device_serial = serial_match.group(1).strip()

        name_match = re.search(
            r"<ParamString.\"t?Patients?Name\">\s*\{(?:\s*<Visible>\s*\"true\"\s*)?\s*\"(.+)\"\s*\}\n",
            header_string,
        )
        patient_name = name_match.group(1) if name_match else None

        for key, buffer in number_buffer.items():
            match = re.search(buffer, header_string)
            if match:
                matches[key] = match.group(2)
                header_string = re.sub(
                    buffer,
                    lambda match: "".join(
                        (match.group(1), ("0" * (len(match.group(2)))), match.group(3))
                    ),
                    header_string,
                )

        for key, buffer in zero_buffer.items():
            match = re.search(buffer, header_string)
            if match:
                matches[key] = match.group(3)
                header_string = re.sub(
                    buffer,
                    lambda match: "".join(
                        (
                            match.group(1),
                            re.sub(r"\d", "0", match.group(3)),
                            match.group(4),
                        )
                    ),
                    header_string,
                )

        # Unlike the two loops above, this one had no `if match` guard, so a
        # header without InstitutionAddress raised AttributeError.
        for key, buffer in x_buffer.items():
            match = re.search(buffer, header_string)
            if match:
                matches[key] = match.group(3)
                header_string = re.sub(
                    buffer,
                    lambda match: "".join(
                        (
                            match.group(1),
                            ("x" * (len(match.group(3)))),
                            match.group(4),
                        )
                    ),
                    header_string,
                )

        for _name in array_text_fields:
            header_string, _captured = TwixAnonymizer._blank_param_array_strings(
                header_string, _name
            )
            if _captured:
                matches[_name] = " | ".join(_captured)

        # Fields that are not Safe Harbor identifiers.
        if keep_non_identifiers:
            for key, buffer in non_identifier_buffer.items():
                match = re.search(buffer, header_string)
                if match:
                    matches[key] = match.group(3)
        else:
            for key, buffer in non_identifier_buffer.items():
                match = re.search(buffer, header_string)
                if match:
                    matches[key] = match.group(3)
                    header_string = re.sub(
                        buffer,
                        lambda match: "".join(
                            (
                                match.group(1),
                                re.sub(r"\d", "0", match.group(3)),
                                match.group(4),
                            )
                        ),
                        header_string,
                    )

        # Age: Safe Harbor allows ages up to 89 and requires anything above to
        # be aggregated into a single "90 or older" category. The replacement is
        # padded to the original width because the header carries byte offsets
        # and the file size must not change.
        age_match = re.search(age_buffer, header_string)
        if age_match:
            raw_age = age_match.group(3)
            matches["Patient_age"] = raw_age
            try:
                age_value = float(raw_age)
            except ValueError:
                age_value = None

            if not keep_non_identifiers:
                replacement = re.sub(r"\d", "0", raw_age)
            elif age_value is not None and age_value > 89:
                replacement = f"90.{'0' * max(len(raw_age) - 3, 1)}"[: len(raw_age)]
                replacement = replacement.ljust(len(raw_age), "0")
                matches["Patient_age_aggregated"] = "90+"
            else:
                replacement = raw_age

            if replacement != raw_age:
                header_string = re.sub(
                    age_buffer,
                    lambda match: "".join(
                        (match.group(1), replacement, match.group(4))
                    ),
                    header_string,
                )

        # Do not anonymize these buffers, but save them
        for key, buffer in meta_buffer.items():
            match = re.search(buffer, header_string)
            if match:
                matches[key] = match.group(2)

        # ------------------------------------------------------------------
        # Value sweeps.
        #
        # Removing a named field only cleans the copy stored under that name. An
        # identifier can also be a *component* of another value: a Siemens UID
        # is built as 1.3.12.2.1107.5.2.<n>.<serial>.<n>.<timestamp>..., so the
        # scanner serial and the acquisition date sit inside every UID the
        # scanner generates. Names and initials likewise end up typed into free
        # text such as tProtocolName. No field list can cover that, so each
        # captured value is swept out of the header wherever it appears.
        #
        # Every replacement is the same length as what it replaces, because the
        # header's byte offsets must stay valid.
        # ------------------------------------------------------------------
        if exam_date:
            header_string = re.sub(
                r"\"[\d\.]*{0}[\d\.]*\"".format(re.escape(exam_date)),
                lambda match: re.sub(r"\w", "x", match.group()),
                header_string,
            )

        if device_serial and len(device_serial) >= 3:
            matches["Device_serial_swept"] = device_serial
            header_string = TwixAnonymizer._sweep_quoted_values(
                header_string, device_serial, "0"
            )

        # Clearing a UID field only cleans the XProtocol copy. The same UID is
        # repeated in the ASCCONV blocks, and those use a different syntax, so
        # the field patterns above never see them. On real XA60 data the study
        # UID issued by the hospital record system survived in four ASCCONV
        # copies after its own fields had been zeroed. So every UID captured
        # above is also swept as a value, wherever else it appears.
        for key, value in list(matches.items()):
            if not isinstance(value, str) or len(value) < 8:
                continue
            if key not in number_buffer:
                continue
            if set(value) <= {"0", ".", "x"}:      # already blank
                continue
            header_string = TwixAnonymizer._sweep_quoted_values(
                header_string, value, "0"
            )

        # Sweep each name component separately: the header spells the name in
        # several ways ('DOE^JANE', 'DOE JANE', sometimes just the surname), so
        # matching the whole string as one unit misses most of them.
        if patient_name:
            parts = [p for p in re.split(r"[\^,\s]+", patient_name) if len(p) >= 3]
            for part in sorted(set(parts), key=len, reverse=True):
                header_string = TwixAnonymizer._sweep_quoted_values(
                    header_string, part, "x", ignore_case=True
                )

        # Refuse to hand back a header whose structure moved. The sweeps edit
        # text in a stream that also contains the XProtocol syntax itself, so a
        # bad edit would corrupt the protocol rather than just lose a value.
        # Failing loudly here is far better than writing an unreadable file.
        TwixAnonymizer._assert_structure_preserved(original_header, header_string)

        return header_string, matches

    @staticmethod
    def _assert_structure_preserved(before: str, after: str) -> None:
        """Raise if anonymization changed anything structural.

        Checks the byte length, the brace balance, the number of parameter
        tokens, and the exact set of parameter key names. Values are expected to
        differ; none of these may.
        """
        if len(before) != len(after):
            raise ValueError(
                f"anonymization changed the header length "
                f"({len(before)} -> {len(after)}); the file's byte offsets "
                f"would no longer be valid"
            )

        for token in ("{", "}", "<Param", ">"):
            if before.count(token) != after.count(token):
                raise ValueError(
                    f"anonymization changed the XProtocol structure: count of "
                    f"{token!r} went {before.count(token)} -> {after.count(token)}"
                )

        key_re = re.compile(r"<Param\w+\.\"([^\"]+)\"")
        keys_before = sorted(key_re.findall(before))
        keys_after = sorted(key_re.findall(after))
        if keys_before != keys_after:
            lost = sorted(set(keys_before) - set(keys_after))
            raise ValueError(
                f"anonymization altered parameter key names, e.g. {lost[:5]}; "
                f"a swept value most likely matched a field name"
            )

    @staticmethod
    def _blank_param_array_strings(header_string: str, name: str) -> tuple:
        """X-fill every quoted value inside a named ParamArray block.

        A ParamArray is not a ParamString, so none of the single-field patterns
        can reach its entries. StudyComment on XA60 looks like

            <ParamArray."StudyComment">
            {
              <DefaultSize> 1
              <MaxSize> 50
              <Default> <ParamString."">{ }
              { "typed text" }
            }

        The block's extent is found by matching braces rather than with a
        regex, because the entries are themselves brace-delimited and nest.
        Quoted strings are skipped during that scan, so a brace inside a value
        cannot unbalance it. Only quoted values are rewritten, and element
        declarations are consumed untouched by the same alternation the value
        sweeps use, so the array's scaffolding -- <DefaultSize>, <MaxSize>, the
        <Default> element -- is left exactly as it was.

        Returns the new header and the non-empty values that were blanked.
        """
        out = header_string
        captured = []
        # Replacements below are the same length as what they replace, so
        # offsets found up front stay valid as the loop rewrites the string.
        for decl in re.finditer(
            r'<ParamArray\."' + re.escape(name) + r'">', header_string
        ):
            start = out.find("{", decl.end())
            if start == -1:
                continue

            depth, i, end = 0, start, -1
            while i < len(out):
                char = out[i]
                if char == '"':
                    closing = out.find('"', i + 1)
                    if closing == -1:
                        break
                    i = closing + 1
                    continue
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
                i += 1
            if end == -1:
                continue

            def replace(match: re.Match) -> str:
                if match.group(1) is not None:
                    return match.group(1)
                inner = match.group(2)[1:-1]
                if inner:
                    captured.append(inner)
                return '"' + "x" * len(inner) + '"'

            block = re.sub(
                r'(<\w+\."[^"]*">)|("[^"\n]*")', replace, out[start:end]
            )
            out = out[:start] + block + out[end:]

        return out, captured

    @staticmethod
    def _sweep_quoted_values(
        header_string: str, needle: str, fill: str, ignore_case: bool = False
    ) -> str:
        """Replace `needle` with same-length `fill` inside quoted values only.

        Sweeping the raw header would be unsafe: XProtocol keywords are plain
        text in the same stream, so a patient surnamed 'Long' would rewrite
        every 'ParamLong' into 'Paramxxxx' and corrupt the protocol. Only
        quoted values are touched, and a quoted key name -- the '"PatientID"'
        in '<ParamString."PatientID">' -- is skipped via the lookaround, so a
        surname that happens to match a field name cannot break the structure
        either.

        Replacements are the same length as what they replace, so the header's
        byte count does not change.
        """
        flags = re.IGNORECASE if ignore_case else 0
        # Letter boundaries, not \b: '_' is a word character, so \b would fail
        # between the '_' and the name in 'svs_se_97_ALPHA' -- exactly the case
        # this sweep exists for. Requiring a non-letter on each side instead
        # still catches an embedded name while refusing to match a name that is
        # merely a prefix of a longer word ('ALPHA' inside 'ALPHABET').
        needle_re = re.compile(
            r"(?<![A-Za-z])" + re.escape(needle) + r"(?![A-Za-z])", flags
        )

        def replace(match: re.Match) -> str:
            # Branch 1: an XProtocol element declaration such as
            # '<ParamString."PatientID">'. It is matched so that it is CONSUMED
            # and returned untouched, and that is what makes the quote pairing
            # sound. The key name is quoted too, so a plain quote-pair scan
            # pairs the key's closing quote with the value's opening quote,
            # consumes both, and silently leaves the value alone. Taking the
            # declaration as a unit first means the next quote seen really does
            # open a value.
            if match.group(1) is not None:
                return match.group(1)
            inner = needle_re.sub(
                lambda m: fill * len(m.group()), match.group(2)[1:-1]
            )
            return f'"{inner}"'

        # A twix header holds the protocol twice over, in two different
        # syntaxes, interleaved: the XProtocol tree
        # ('<ParamString."key">  { "value" }') and one or more ASCCONV/MeasYaps
        # blocks ('key = "value"'). Sweeping only inside braces reaches the
        # first and misses the second entirely -- on real XA60 data that left
        # the scanner serial intact inside the ASCCONV copies of
        # tReferenceImage0/1/2. Matching quoted strings directly, with
        # declarations consumed first, covers both.
        return re.sub(r'(<\w+\."[^"]*">)|("[^"\n]*")', replace, header_string)

    @staticmethod
    def anonymize_twix_vd(
        fin: IO, fout: IO, meta_only: bool = False,
        keep_non_identifiers: bool = False,
    ) -> str | dict:
        """
        Anonymizes a TWIX VD file.

        Args:
            fin (file): The input file object.
            fout (file): The output file object.
            meta_only (bool, optional): If True, only save the metadata, but do not write anonymized file. Defaults to False.

        Returns:
            Union[str, dict]: The name of the output file and a dictionary of matches found during anonymization.

        Credit:
            This method was adapted from the original implementation by the authors of https://github.com/openmrslab/suspect/blob/master/suspect/io/twix.py
        """
        twix_id, num_measurements = struct.unpack("II", fin.read(8))

        if not meta_only:
            fout.write(struct.pack("II", twix_id, num_measurements))

        # One entry per measurement. This used to be a single `matches` variable
        # reassigned each iteration and returned after the loop, so a file with
        # several measurements logged only the last one.
        all_matches = []

        for i in range(num_measurements):
            fin.seek(8 + 152 * i)
            meas_id, file_id, offset, length, patient_name, protocol_name = (
                struct.unpack("IIQQ64s64s", fin.read(152))
            )
            anon_patient_name = ("x" * 64).encode("latin-1")

            fin.seek(offset)
            # read the header and anonymize it
            header_size = struct.unpack("I", fin.read(4))[0]
            header = fin.read(header_size - 4)
            header_string = header[:-24].decode("latin-1")

            anonymized_header, matches = TwixAnonymizer.anonymize_twix_header(
                header_string=header_string,
                keep_non_identifiers=keep_non_identifiers,
            )
            matches["measurement"] = i
            all_matches.append(matches)

            # The RAID entry carries its own 64-byte copy of the protocol name,
            # outside the XProtocol header. It used to be written through
            # untouched, so a name an operator typed at the console survived
            # here even after the header copy had been swept. The protocol name
            # is not itself an identifier, so it is not blanked -- identifiers
            # are swept out of it, the same treatment the header gets.
            anon_protocol_name = TwixAnonymizer._sweep_fixed_field(
                protocol_name,
                [matches.get("Patient_name"), matches.get("Device_serial")],
            )

            if not meta_only:
                fout.seek(8 + 152 * i)
                fout.write(
                    struct.pack(
                        "IIQQ64s64s",
                        meas_id,
                        file_id,
                        offset,
                        length,
                        anon_patient_name,
                        anon_protocol_name,
                    )
                )

                fout.seek(offset)
                fout.write(struct.pack("I", header_size))
                fout.write(anonymized_header.encode("latin1"))
                fout.write(header[-24:])
                fout.write(fin.read(length - header_size))

        return fout.name, all_matches

    @staticmethod
    def _sweep_fixed_field(raw: bytes, needles: list) -> bytes:
        """Sweep identifiers out of a fixed-width byte field, keeping its width.

        Used for the 64-byte patient and protocol name fields in a VD/VE/XA
        RAID entry. The field is null-padded, so the text is swept and the
        original padding restored to keep the struct exactly 64 bytes.
        """
        width = len(raw)
        text = raw.decode("latin-1")
        body = text.rstrip("\x00")
        padding = text[len(body):]

        for needle in needles:
            if not needle:
                continue
            for part in re.split(r"[\^,\s]+", str(needle)):
                if len(part) < 3:
                    continue
                part_re = re.compile(
                    r"(?<![A-Za-z])" + re.escape(part) + r"(?![A-Za-z])",
                    re.IGNORECASE,
                )
                body = part_re.sub(lambda m: "x" * len(m.group()), body)

        out = (body + padding).encode("latin-1")
        if len(out) != width:                      # paranoia: width is load-bearing
            out = out[:width].ljust(width, b"\x00")
        return out

    @staticmethod
    def anonymize_twix_vb(
        fin: IO, fout: IO, meta_only: bool = False,
        keep_non_identifiers: bool = False,
    ) -> str | dict:
        """
        Anonymizes a TWIX VB file.

        Args:
            fin (file): The input file object.
            fout (file): The output file object.
            meta_only (bool, optional): If True, only save the metadata, but do not write anonymized file. Defaults to False.

        Returns:
            Union[str, dict]: The name of the output file and a dictionary of matches found during anonymization.

        Credit:
            This method was adapted from the original implementation by the authors of https://github.com/openmrslab/suspect/blob/master/suspect/io/twix.py
        """

        # first four bytes are the size of the header
        header_size = struct.unpack("I", fin.read(4))[0]

        # read the rest of the header minus the four bytes we already read
        header = fin.read(header_size - 4)
        # last 24 bytes of the header contain non-strings
        header_string = header[:-24].decode("latin-1")

        anonymized_header, matches = TwixAnonymizer.anonymize_twix_header(
            header_string=header_string,
            keep_non_identifiers=keep_non_identifiers,
        )

        if not meta_only:
            fout.write(struct.pack("I", header_size))
            fout.write(anonymized_header.encode("latin-1"))
            fout.write(header[-24:])
            fout.write(fin.read())

        # A list for symmetry with the VD path, which has one entry per
        # measurement. VB files hold a single measurement.
        matches["measurement"] = 0
        return fout.name, [matches]


def anonymize_twix(
    input_path: str, save_path: str, meta_only: bool = False,
    keep_non_identifiers: bool = False, in_place: bool = False,
    overwrite: bool = False,
):
    """
    Anonymizes TWIX files located at the given input path and saves the anonymized files at the specified save path.

    Args:
        input_path (str): The path to the TWIX file or directory containing TWIX files to be anonymized.
        save_path (str): The path to save the anonymized files.
        meta_only (bool, optional): If True, only save the metadata, but do not write anonymized file. Defaults to False.

    Raises:
        FileNotFoundError: If the input_path does not exist.

    """
    assert Path(input_path).exists(), f"{input_path} does not exist."

    os.makedirs(save_path, exist_ok=True)

    if Path(input_path).is_dir():
        files = [path for path in glob(f"{input_path}/*.dat")]
        folder_len = len(files)
        if meta_only:
            logging.info(f"Only saving metadata! Not writing anonymized files.")
        else:
            logging.info(f"Will save anonymized files in {save_path}.")
        logging.info(f"Anonymizing all files in {input_path}.")
        logging.info(f"Total of {folder_len} files.")

        csv_path = Path(save_path, f"{Path(input_path).name}.csv")

        for filename in tqdm(
            files, desc="Anonymizing files", total=folder_len, unit="files"
        ):
            anonymizer = TwixAnonymizer(
                filename, save_path, csv_path, meta_only,
                keep_non_identifiers, in_place, overwrite,
            )
            anonymizer.read_and_anonymize()

    else:
        logging.info(f"Anonymizing {input_path}.")
        csv_path = Path(save_path, f"{Path(input_path).stem}.csv")
        if meta_only:
            logging.info(f"Only saving metadata! Not writing anonymized files.")
        anonymizer = TwixAnonymizer(
            input_path, save_path, csv_path, meta_only,
            keep_non_identifiers, in_place, overwrite,
        )
        anonymizer.read_and_anonymize()