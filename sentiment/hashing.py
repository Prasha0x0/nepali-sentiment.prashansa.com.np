def word_hash(word):
    """FNV-1a over UTF-8. Returned as 16 hex digits, MSB first."""
    value = 0xCBF29CE484222325
    for byte in word.encode("utf8"):
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"
