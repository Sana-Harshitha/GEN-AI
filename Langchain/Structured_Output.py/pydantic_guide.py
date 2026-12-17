"""
================================================================================
MASTERCLASS: PYDANTIC COMPLETE GUIDE (Without LangChain)
Based on CampusX Generative AI using LangChain Series
================================================================================

WHAT IS PYDANTIC?
- Pydantic is a data validation and data parsing library for Python.
- It ensures that the data you work with is correct, structured, and type-safe.
- Unlike Python's native type hints (which are purely advisory for linters/IDEs 
  and do nothing at runtime), Pydantic actively validates data when an object is 
  instantiated, automatically converting types (coercion) and raising descriptive 
  validation errors if data fails constraints.

WHY DO WE NEED PYDANTIC?
1. Runtime Data Validation: Catches bad data types before they cause bugs deep down.
2. Type Coercion: Automatically converts compatible types (e.g., string '32' to int 32).
3. Default Values & Optional Fields: Handles missing data gracefully.
4. Advanced Constraints: Restricts values using length, ranges, email formats, etc.
5. Serialization: Easily converts data models into dictionaries or JSON format.

================================================================================
"""

from typing import Optional, List
from pydantic import BaseModel, Field, EmailStr, ValidationError, field_validator


# ==============================================================================
# SECTION 1: BASIC PYDANTIC MODEL & TYPE COERCION
# ==============================================================================
"""
- BaseModel is the core class in Pydantic that you inherit from to create data models.
- Type Coercion: Pydantic will automatically attempt to cast types if they make sense.
  For example, if a field expects an integer (`int`) and you pass a string containing 
  a number (e.g., `'32'`), Pydantic will successfully coerce it into an integer (`32`).
- Validation Error: If the data cannot be converted (e.g., passing `'abc'` into an `int`), 
  Pydantic raises a clear `ValidationError` indicating the exact field and reason.
"""

class StudentBasic(BaseModel):
    name: str
    age: int
    cgpa: float


print("--- 1. Testing Basic Model & Coercion ---")
try:
    # Notice 'age' and 'cgpa' are passed as strings, but Pydantic will coerce them
    incoming_data = {"name": "Nitish", "age": "32", "cgpa": "8.5"}
    student = StudentBasic(**incoming_data)
    
    print("Successfully validated and coerced data:")
    print(student)
    print(f"Types -> name: {type(student.name)}, age: {type(student.age)}, cgpa: {type(student.cgpa)}")
except ValidationError as e:
    print(e)


# ==============================================================================
# SECTION 2: OPTIONAL FIELDS & DEFAULT VALUES
# ==============================================================================
"""
- Optional Fields: Handled using `Optional[type]` or `type | None`. If a field is 
  optional and not provided, it defaults to `None`.
- Default Values: You can assign default values directly inside the field definition 
  (e.g., `status: str = "active"`). If a key is missing during initialization, 
  it picks up the default value automatically.
"""

class StudentWithOptions(BaseModel):
    name: str
    age: Optional[int] = None       # Can be None if missing
    email: Optional[EmailStr] = None # Validates proper email format if provided
    role: str = "student"            # Default value assigned if not passed


print("\n--- 2. Testing Optional Fields & Defaults ---")
student_partial = StudentWithOptions(name="Rahul")
print(student_partial)


# ==============================================================================
# SECTION 3: THE FIELD() FUNCTION (CONSTRAINTS & METADATA)
# ==============================================================================
"""
- The `Field()` function allows you to add extra constraints, descriptions, and rules 
  to individual attributes.
- Constraints available via Field:
  - Numeric ranges: `gt` (greater than), `ge` (greater than or equal), 
    `lt` (less than), `le` (less than or equal).
  - String constraints: `min_length`, `max_length`, `pattern` (regex).
  - Documentation: `description` (useful for LLMs when binding schemas).
"""

class StudentWithConstraints(BaseModel):
    name: str = Field(..., description="The full name of the student")
    age: int = Field(..., gt=0, lt=120, description="Age must be between 1 and 119")
    cgpa: float = Field(..., ge=0.0, le=10.0, description="CGPA on a scale of 0 to 10")


print("\n--- 3. Testing Field Constraints ---")
try:
    # This will fail because cgpa (12.0) is greater than le=10.0 constraint
    bad_data = {"name": "Aman", "age": 22, "cgpa": 12.0}
    StudentWithConstraints(**bad_data)
except ValidationError as e:
    print("Caught expected validation error for out-of-range CGPA:")
    print(e)


# ==============================================================================
# SECTION 4: CUSTOM FIELD VALIDATORS (`@field_validator`)
# ==============================================================================
"""
- Sometimes built-in types and constraints aren't enough, and you need custom 
  business logic validation.
- Pydantic provides the `@field_validator` decorator to write custom check functions 
  for specific fields.
- Example: Ensuring an email strictly belongs to a specific domain (e.g., tcs.com).
"""

class Employee(BaseModel):
    name: str
    email: str

    @field_validator("email")
    @classmethod
    def validate_tcs_email(cls, value: str) -> str:
        """Custom validator to check if corporate email ends with @tcs.com"""
        if not value.endswith("@tcs.com"):
            raise ValueError("Email must be a valid company email ending with @tcs.com")
        return value


print("\n--- 4. Testing Custom Field Validators ---")
try:
    # This will fail custom validation
    Employee(name="Harshitha", email="harshitha@gmail.com")
except ValidationError as e:
    print("Caught custom validator error:")
    print(e)


# ==============================================================================
# SECTION 5: SERIALIZATION (CONVERTING MODELS TO DICTS & JSON)
# ==============================================================================
"""
- Once data is validated and stored inside a Pydantic model instance, you can 
  easily convert it back into standard Python structures:
  - `.model_dump()` converts the model into a standard Python dictionary.
  - `.model_dump_json()` converts the model directly into a JSON formatted string.
"""

class CourseRegistration(BaseModel):
    student_name: str
    course_code: str
    credits: int


print("\n--- 5. Testing Serialization ---")
reg = CourseRegistration(student_name="Harshitha", course_code="CS101", credits=4)

# Convert to Python Dictionary
reg_dict = reg.model_dump()
print(f"Dictionary output: {reg_dict} | Type: {type(reg_dict)}")

# Convert to JSON String
reg_json = reg.model_dump_json()
print(f"JSON output: {reg_json} | Type: {type(reg_json)}")