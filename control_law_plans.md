# Control Law Planning

We need to expand the capabilities of the control laws to be extended to do:
- Closed Loop control where the environment sends the control law time information every
  frame
    - We really only care about Random Environment currently and will extend later on
- Combine control laws into a "Master" control law that allows them to mix and match
  parameters
    - Master control law acts as a wrapper around control classes
        - Still needs to be compatible with functions (but not using new stuff like
          close loop control)
    - Some ideas are main control theory, regularization, etc.
    - Need to compile a list of control classes, functions, etc.
        - Apparently ForceFinder already has a working architecture for this

- Control Law class
    - Will take inputs of RandomMetadata, SysIdPackage, HardwareMetadata
    - Will have properties that return the values from these packages
    - Will have functions such as respond_to_time_data that teh data analysis process
      runs to send new information to classes
    - Control law class will have some attribute to tell Master control law wrapper
      which environments it is valid for

## Plans
- Implement a popout dialog box for selecting control laws in the RandomUI
  - Create a ControlLawUtilities file
    - [x] Standardize ControlLawTypes
      - [x] Remove Generator support
    - Move load module into utilities
    - Move control law parameters into utilities
  - Create UI dialog popout for importing control laws (This will be the master control law UI)
    - Make sure this works with python modules from other packages
    - Have ui autodetect ,*, parameters as neccessary inputs and give user UI to input
      them
        - Have defaults built in
        - Add in control law set widget type in the new control law dialog
    - This should start purely for Random Environment then be ported over to the other ones
  - Build out abstract control law infrastructure
    - 




- Control laws wi