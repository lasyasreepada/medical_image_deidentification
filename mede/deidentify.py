# -*- coding: utf-8 -*-
"""
De-Identification of Medical Imaging Data: A Comprehensive Tool for Ensuring Patient Privacy

Authors: Moritz Rempe & Lukas Heine
"""
import argparse
import logging

logging.basicConfig(level=logging.INFO)


def _configure_torch(processes: int) -> None:
    """Configure PyTorch only when a torch-backed feature is requested."""
    import torch

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.autograd.set_detect_anomaly(True)
    torch.set_num_threads(processes)


def main():
    """Main function to run the deidentification process."""
    parser = argparse.ArgumentParser(
        prog="deidentify.py", epilog="If you find this useful, please cite our work."
    )
    parser.add_argument(
        "-v",
        "--verbose",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "-t",
        "--text-removal",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--refine",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Enable interactive refinement of text removal results.",
    )
    parser.add_argument(
        "-i",
        "--input",
        required=False,
        default=None,
        help="Path to the input data.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        required=False,
        default=None,
        help="Path to save the output data.",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="GPU device number. (default 0)",
    )
    parser.add_argument(
        "-s",
        "--skull_strip",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "-de",
        "--deface",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "-tw",
        "--twix",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Process MRI raw data (twix format) and anonymize metadata.",
    )
    parser.add_argument(
        "--twix-keep-non-identifiers",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Keep twix header fields that are not HIPAA Safe Harbor "
        "identifiers: patient sex, weight, height and the protocol version. "
        "Ages up to 89 are kept as-is and ages over 89 are aggregated to 90, "
        "rather than every age being removed. Date of birth is always removed. "
        "Default is off, which removes all of them.",
    )
    parser.add_argument(
        "--twix-in-place",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Anonymize twix files in place: write a temporary file beside each "
        "input and atomically replace it, rather than writing copies into the "
        "output directory. Halves the disk needed and keeps the original "
        "filenames. The input files are modified, so keep a backup.",
    )
    parser.add_argument(
        "--twix-overwrite",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Replace an existing output file of the same name instead of "
        "skipping it.",
    )
    parser.add_argument(
        "--twix-meta-only",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Scan twix headers and write the metadata CSV without writing an "
        "anonymized file. Use this to inspect what would be found first. NOTE: "
        "the CSV holds the real values read out of the headers, so keep it "
        "away from the data you intend to share.",
    )
    parser.add_argument(
        "-w",
        "--wsi",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Anonymize WSI label and overview file.",
    )
    parser.add_argument(
        "-r",
        "--rename",
        required=False,
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Rename files to UUIDs, preserving slice order for series.",
    )
    parser.add_argument(
        "-p",
        "--processes",
        required=False,
        default=1,
        type=int,
        help="Number of processes to use for multiprocessing.",
    )
    parser.add_argument(
        "-d",
        "--deidentification-profile",
        choices=[
            "basicProfile",
            "cleanDescOpt",
            "cleanGraphOpt",
            "cleanStructContOpt",
            "rtnDevIdOpt",
            "rtnInstIdOpt",
            "rtnLongFullDatesOpt",
            "rtnLongModifDatesOpt",
            "rtnPatCharsOpt",
            "rtnSafePrivOpt",
            "rtnUIDsOpt",
        ],
        required=False,
        nargs="+",
        default=None,
        help="Which DICOM deidentification profile(s) to apply. (default None)",
    )

    args = parser.parse_args()

    if args.skull_strip or args.deface or args.text_removal:
        _configure_torch(args.processes)

    _input = args.input
    _out = args.output

    if args.deidentification_profile is not None:
        from mede.dicom_deidentification import DicomDeidentifier

        dicom_deidentifier = DicomDeidentifier(
            args.deidentification_profile,
            processes=args.processes,
            out_path=args.output,
            verbose=args.verbose,
        )
        dicom_deidentifier(_input)
        _input = _out
    else:
        logging.info(
            "No DICOM deidentification profile specified. No Metadata anonymization will be performed!"
        )

    if args.wsi:
        from mede.wsi_deidentification import WSIDeidentifier

        wsi_deidentifier = WSIDeidentifier(verbose=args.verbose, out_path=args.output)
        wsi_deidentifier(_input)
        _input = _out

    if args.skull_strip or args.deface:
        from mede.dicom_skullstrip_defacing import Inference

    if args.skull_strip:
        skull_strip = Inference(
            output_path=args.output, gpu=args.gpu, skullstrip=True, verbose=args.verbose
        )
        skull_strip(_input)
        _input = _out

    if args.deface:
        deface = Inference(
            output_path=args.output, gpu=args.gpu, deface=True, verbose=args.verbose
        )
        deface(_input)
        _input = _out

    if args.twix:
        from mede.twix_deidentification import anonymize_twix

        anonymize_twix(
            _input,
            args.output,
            meta_only=args.twix_meta_only,
            keep_non_identifiers=args.twix_keep_non_identifiers,
            in_place=args.twix_in_place,
            overwrite=args.twix_overwrite,
        )
        _input = _out

    if args.text_removal:
        from mede.text_detection import TextRemoval

        txt_removal = TextRemoval(output_path=args.output, verbose=args.verbose, interactive=args.refine)
        txt_removal(_input)
        _input = _out

    if args.rename:
        from mede.rename import Rename

        rename = Rename(input_path=args.input, output_path=args.output)
        rename()

if __name__ == "__main__":
    main()
