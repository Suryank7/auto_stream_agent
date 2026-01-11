def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Captures lead details (name, email, platform) and prints them.
    This is a mock function for the assignment.
    """
    result = f"Lead captured successfully: {name}, {email}, {platform}"
    print(result)
    return result
