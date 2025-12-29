"""
PE Feature Extractor

Extracts features from Windows Portable Executable (PE) files for malware classification.
Uses pefile library for safe static analysis without execution.
"""

import hashlib
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import pefile

# Suspicious API calls commonly used by malware
SUSPICIOUS_APIS = {
    # Code injection
    "VirtualAlloc", "VirtualAllocEx", "VirtualProtect", "VirtualProtectEx",
    "WriteProcessMemory", "ReadProcessMemory", "CreateRemoteThread",
    "NtCreateThreadEx", "RtlCreateUserThread", "QueueUserAPC",
    # Process manipulation
    "CreateProcess", "CreateProcessA", "CreateProcessW",
    "OpenProcess", "TerminateProcess", "CreateToolhelp32Snapshot",
    "Process32First", "Process32Next",
    # DLL injection
    "LoadLibrary", "LoadLibraryA", "LoadLibraryW", "LoadLibraryEx",
    "GetProcAddress", "LdrLoadDll",
    # Registry manipulation
    "RegCreateKey", "RegSetValue", "RegOpenKey", "RegDeleteKey",
    "RegCreateKeyEx", "RegSetValueEx", "RegOpenKeyEx",
    # File operations
    "CreateFile", "WriteFile", "DeleteFile", "MoveFile", "CopyFile",
    "CreateFileMapping", "MapViewOfFile",
    # Network
    "WSAStartup", "socket", "connect", "send", "recv",
    "InternetOpen", "InternetConnect", "HttpOpenRequest", "HttpSendRequest",
    "URLDownloadToFile", "URLDownloadToCacheFile",
    # Anti-debugging/analysis
    "IsDebuggerPresent", "CheckRemoteDebuggerPresent", "NtQueryInformationProcess",
    "GetTickCount", "QueryPerformanceCounter", "OutputDebugString",
    # Crypto
    "CryptAcquireContext", "CryptCreateHash", "CryptHashData",
    "CryptDeriveKey", "CryptEncrypt", "CryptDecrypt",
    # Keylogging
    "SetWindowsHookEx", "GetAsyncKeyState", "GetKeyState", "GetKeyboardState",
    # Privilege escalation
    "AdjustTokenPrivileges", "OpenProcessToken", "LookupPrivilegeValue",
    # Service manipulation
    "CreateService", "OpenService", "StartService", "ControlService",
}

# Suspicious DLLs
SUSPICIOUS_DLLS = {
    "ntdll.dll", "kernel32.dll", "advapi32.dll", "ws2_32.dll", "wsock32.dll",
    "wininet.dll", "urlmon.dll", "user32.dll", "crypt32.dll",
}


class PEFeatureExtractor:
    """
    Extracts security-relevant features from PE files for malware classification.
    
    Features are aligned with the EMBER dataset format for compatibility.
    """
    
    def __init__(self):
        """Initialize the feature extractor."""
        self.feature_names = self._get_feature_names()
    
    def extract_features(self, file_path: str) -> Dict[str, Any]:
        """
        Extract all features from a PE file.
        
        Args:
            file_path: Path to the PE file
            
        Returns:
            Dictionary containing all extracted features
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            pefile.PEFormatError: If the file is not a valid PE
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Read file bytes for hash and histogram calculations
        with open(file_path, "rb") as f:
            file_bytes = f.read()
        
        # Parse PE file
        try:
            pe = pefile.PE(file_path, fast_load=False)
        except pefile.PEFormatError as e:
            raise pefile.PEFormatError(f"Invalid PE file: {e}")
        
        try:
            features = {
                "general": self._extract_general_info(file_path, file_bytes, pe),
                "header": self._extract_header_info(pe),
                "sections": self._extract_section_info(pe),
                "imports": self._extract_import_info(pe),
                "exports": self._extract_export_info(pe),
                "byte_histogram": self._calculate_byte_histogram(file_bytes),
                "byte_entropy": self._calculate_byte_entropy(file_bytes),
                "strings": self._extract_strings(file_bytes),
            }
            
            # Add computed hashes
            features["hashes"] = self._calculate_hashes(file_bytes, pe)
            
            return features
            
        finally:
            pe.close()
    
    def _extract_general_info(self, file_path: str, file_bytes: bytes, pe: pefile.PE) -> Dict[str, Any]:
        """Extract general file information."""
        virtual_size = sum(
            section.Misc_VirtualSize 
            for section in pe.sections
        )
        
        return {
            "file_size": len(file_bytes),
            "virtual_size": virtual_size,
            "has_debug": int(hasattr(pe, "DIRECTORY_ENTRY_DEBUG")),
            "has_relocations": int(hasattr(pe, "DIRECTORY_ENTRY_BASERELOC")),
            "has_resources": int(hasattr(pe, "DIRECTORY_ENTRY_RESOURCE")),
            "has_signature": int(hasattr(pe, "DIRECTORY_ENTRY_SECURITY")),
            "has_tls": int(hasattr(pe, "DIRECTORY_ENTRY_TLS")),
            "num_sections": len(pe.sections),
            "num_symbols": pe.FILE_HEADER.NumberOfSymbols,
        }
    
    def _extract_header_info(self, pe: pefile.PE) -> Dict[str, Any]:
        """Extract PE header information."""
        optional = pe.OPTIONAL_HEADER
        file_header = pe.FILE_HEADER
        
        # Calculate timestamp
        timestamp = file_header.TimeDateStamp
        
        # Get characteristics flags
        characteristics = file_header.Characteristics
        
        return {
            "machine": file_header.Machine,
            "timestamp": timestamp,
            "num_sections": file_header.NumberOfSections,
            "pointer_to_symbol_table": file_header.PointerToSymbolTable,
            "characteristics": characteristics,
            "is_dll": int(bool(characteristics & 0x2000)),
            "is_executable": int(bool(characteristics & 0x0002)),
            "magic": optional.Magic,
            "major_linker_version": optional.MajorLinkerVersion,
            "minor_linker_version": optional.MinorLinkerVersion,
            "size_of_code": optional.SizeOfCode,
            "size_of_initialized_data": optional.SizeOfInitializedData,
            "size_of_uninitialized_data": optional.SizeOfUninitializedData,
            "address_of_entry_point": optional.AddressOfEntryPoint,
            "base_of_code": optional.BaseOfCode,
            "image_base": optional.ImageBase,
            "section_alignment": optional.SectionAlignment,
            "file_alignment": optional.FileAlignment,
            "major_os_version": optional.MajorOperatingSystemVersion,
            "minor_os_version": optional.MinorOperatingSystemVersion,
            "major_image_version": optional.MajorImageVersion,
            "minor_image_version": optional.MinorImageVersion,
            "major_subsystem_version": optional.MajorSubsystemVersion,
            "minor_subsystem_version": optional.MinorSubsystemVersion,
            "size_of_image": optional.SizeOfImage,
            "size_of_headers": optional.SizeOfHeaders,
            "checksum": optional.CheckSum,
            "subsystem": optional.Subsystem,
            "dll_characteristics": optional.DllCharacteristics,
            "size_of_stack_reserve": optional.SizeOfStackReserve,
            "size_of_stack_commit": optional.SizeOfStackCommit,
            "size_of_heap_reserve": optional.SizeOfHeapReserve,
            "size_of_heap_commit": optional.SizeOfHeapCommit,
            "loader_flags": optional.LoaderFlags,
            "number_of_rva_and_sizes": optional.NumberOfRvaAndSizes,
        }
    
    def _extract_section_info(self, pe: pefile.PE) -> List[Dict[str, Any]]:
        """Extract information about PE sections."""
        sections = []
        
        for section in pe.sections:
            try:
                name = section.Name.decode("utf-8").rstrip("\x00")
            except (UnicodeDecodeError, AttributeError):
                name = str(section.Name).rstrip("\x00")
            
            # Calculate section entropy
            section_data = section.get_data()
            entropy = self._calculate_entropy(section_data)
            
            # Calculate raw/virtual size ratio
            raw_size = section.SizeOfRawData
            virtual_size = section.Misc_VirtualSize
            size_ratio = raw_size / virtual_size if virtual_size > 0 else 0
            
            sections.append({
                "name": name,
                "virtual_size": virtual_size,
                "virtual_address": section.VirtualAddress,
                "raw_size": raw_size,
                "pointer_to_raw_data": section.PointerToRawData,
                "characteristics": section.Characteristics,
                "entropy": entropy,
                "size_ratio": size_ratio,
                "is_executable": int(bool(section.Characteristics & 0x20000000)),
                "is_writable": int(bool(section.Characteristics & 0x80000000)),
                "is_readable": int(bool(section.Characteristics & 0x40000000)),
            })
        
        return sections
    
    def _extract_import_info(self, pe: pefile.PE) -> Dict[str, Any]:
        """Extract import table information."""
        imports = {
            "num_imports": 0,
            "num_dlls": 0,
            "dll_names": [],
            "function_names": [],
            "suspicious_imports": [],
            "suspicious_import_count": 0,
        }
        
        if not hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
            return imports
        
        dll_counter = Counter()
        all_functions = []
        suspicious = []
        
        for entry in pe.DIRECTORY_ENTRY_IMPORT:
            try:
                dll_name = entry.dll.decode("utf-8").lower()
            except (UnicodeDecodeError, AttributeError):
                dll_name = str(entry.dll).lower()
            
            dll_counter[dll_name] += 1
            
            for imp in entry.imports:
                if imp.name:
                    try:
                        func_name = imp.name.decode("utf-8")
                    except (UnicodeDecodeError, AttributeError):
                        func_name = str(imp.name)
                    
                    all_functions.append(func_name)
                    
                    # Check for suspicious APIs
                    if func_name in SUSPICIOUS_APIS:
                        suspicious.append(func_name)
        
        imports["num_imports"] = len(all_functions)
        imports["num_dlls"] = len(dll_counter)
        imports["dll_names"] = list(dll_counter.keys())
        imports["function_names"] = all_functions
        imports["suspicious_imports"] = suspicious
        imports["suspicious_import_count"] = len(suspicious)
        
        return imports
    
    def _extract_export_info(self, pe: pefile.PE) -> Dict[str, Any]:
        """Extract export table information."""
        exports = {
            "num_exports": 0,
            "export_names": [],
        }
        
        if not hasattr(pe, "DIRECTORY_ENTRY_EXPORT"):
            return exports
        
        export_names = []
        for exp in pe.DIRECTORY_ENTRY_EXPORT.symbols:
            if exp.name:
                try:
                    name = exp.name.decode("utf-8")
                except (UnicodeDecodeError, AttributeError):
                    name = str(exp.name)
                export_names.append(name)
        
        exports["num_exports"] = len(export_names)
        exports["export_names"] = export_names
        
        return exports
    
    def _calculate_byte_histogram(self, data: bytes) -> List[int]:
        """Calculate 256-bin byte histogram."""
        histogram = [0] * 256
        for byte in data:
            histogram[byte] += 1
        
        # Normalize by file size
        total = len(data)
        if total > 0:
            histogram = [count / total for count in histogram]
        
        return histogram
    
    def _calculate_byte_entropy(self, data: bytes, window_size: int = 2048) -> Dict[str, float]:
        """Calculate entropy statistics across the file."""
        if len(data) == 0:
            return {"mean": 0, "min": 0, "max": 0, "std": 0}
        
        entropies = []
        for i in range(0, len(data), window_size):
            chunk = data[i:i + window_size]
            if len(chunk) > 0:
                entropies.append(self._calculate_entropy(chunk))
        
        if not entropies:
            return {"mean": 0, "min": 0, "max": 0, "std": 0}
        
        import numpy as np
        entropies = np.array(entropies)
        
        return {
            "mean": float(np.mean(entropies)),
            "min": float(np.min(entropies)),
            "max": float(np.max(entropies)),
            "std": float(np.std(entropies)),
        }
    
    def _calculate_entropy(self, data: bytes) -> float:
        """Calculate Shannon entropy of data."""
        if len(data) == 0:
            return 0.0
        
        counter = Counter(data)
        length = len(data)
        
        entropy = 0.0
        for count in counter.values():
            probability = count / length
            if probability > 0:
                entropy -= probability * math.log2(probability)
        
        return entropy
    
    def _extract_strings(self, data: bytes, min_length: int = 5) -> Dict[str, Any]:
        """Extract printable strings and patterns from the file."""
        # ASCII strings
        ascii_pattern = rb"[\x20-\x7e]{" + str(min_length).encode() + rb",}"
        ascii_strings = re.findall(ascii_pattern, data)
        
        # Decode strings
        decoded_strings = []
        for s in ascii_strings:
            try:
                decoded_strings.append(s.decode("ascii"))
            except UnicodeDecodeError:
                pass
        
        # Look for suspicious patterns
        urls = []
        ips = []
        emails = []
        file_paths = []
        registry_keys = []
        
        url_pattern = r"https?://[^\s<>\"'{}|\\^`\[\]]+"
        ip_pattern = r"\b(?:\d{1,3}\.){3}\d{1,3}\b"
        email_pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
        path_pattern = r"[A-Za-z]:\\[^\s<>\"'|*?\0]+"
        registry_pattern = r"HKEY_[A-Z_]+\\[^\s<>\"']+"
        
        for string in decoded_strings:
            urls.extend(re.findall(url_pattern, string))
            ips.extend(re.findall(ip_pattern, string))
            emails.extend(re.findall(email_pattern, string))
            file_paths.extend(re.findall(path_pattern, string))
            registry_keys.extend(re.findall(registry_pattern, string))
        
        return {
            "num_strings": len(decoded_strings),
            "avg_string_length": sum(len(s) for s in decoded_strings) / max(len(decoded_strings), 1),
            "urls": list(set(urls)),
            "ips": list(set(ips)),
            "emails": list(set(emails)),
            "file_paths": list(set(file_paths)),
            "registry_keys": list(set(registry_keys)),
            "has_urls": len(urls) > 0,
            "has_ips": len(ips) > 0,
        }
    
    def _calculate_hashes(self, data: bytes, pe: pefile.PE) -> Dict[str, str]:
        """Calculate various hashes of the file."""
        md5 = hashlib.md5(data).hexdigest()
        sha1 = hashlib.sha1(data).hexdigest()
        sha256 = hashlib.sha256(data).hexdigest()
        
        # Import hash (imphash)
        try:
            imphash = pe.get_imphash()
        except Exception:
            imphash = ""
        
        return {
            "md5": md5,
            "sha1": sha1,
            "sha256": sha256,
            "imphash": imphash,
        }
    
    def _get_feature_names(self) -> List[str]:
        """Get ordered list of feature names for vectorization."""
        names = []
        
        # General features (9)
        general_features = [
            "file_size", "virtual_size", "has_debug", "has_relocations",
            "has_resources", "has_signature", "has_tls", "num_sections", "num_symbols"
        ]
        names.extend([f"general_{f}" for f in general_features])
        
        # Header features (32)
        header_features = [
            "machine", "timestamp", "num_sections", "pointer_to_symbol_table",
            "characteristics", "is_dll", "is_executable", "magic",
            "major_linker_version", "minor_linker_version", "size_of_code",
            "size_of_initialized_data", "size_of_uninitialized_data",
            "address_of_entry_point", "base_of_code", "image_base",
            "section_alignment", "file_alignment", "major_os_version",
            "minor_os_version", "major_image_version", "minor_image_version",
            "major_subsystem_version", "minor_subsystem_version", "size_of_image",
            "size_of_headers", "checksum", "subsystem", "dll_characteristics",
            "size_of_stack_reserve", "size_of_stack_commit", "size_of_heap_reserve",
            "size_of_heap_commit", "loader_flags", "number_of_rva_and_sizes"
        ]
        names.extend([f"header_{f}" for f in header_features])
        
        # Section features (max 10 sections * 11 features = 110)
        section_features = [
            "virtual_size", "virtual_address", "raw_size", "pointer_to_raw_data",
            "characteristics", "entropy", "size_ratio", "is_executable",
            "is_writable", "is_readable"
        ]
        for i in range(10):
            names.extend([f"section_{i}_{f}" for f in section_features])
        
        # Import features (5)
        import_features = [
            "num_imports", "num_dlls", "suspicious_import_count"
        ]
        names.extend([f"imports_{f}" for f in import_features])
        
        # Export features (1)
        names.append("exports_num_exports")
        
        # Byte histogram (256)
        names.extend([f"histogram_{i}" for i in range(256)])
        
        # Byte entropy (4)
        entropy_features = ["mean", "min", "max", "std"]
        names.extend([f"entropy_{f}" for f in entropy_features])
        
        # String features (4)
        string_features = ["num_strings", "avg_string_length", "has_urls", "has_ips"]
        names.extend([f"strings_{f}" for f in string_features])
        
        return names
